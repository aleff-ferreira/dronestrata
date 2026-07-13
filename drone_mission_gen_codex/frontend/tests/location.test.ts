import { describe, expect, it } from "vitest";
import { createDefaultState } from "../src/core/defaults";
import {
  accuracyCircleGeojson,
  accuracyLabel,
  fixFromPosition,
  isPreciseLocation,
  locationUnavailableMessage,
  shouldAutoLocate,
  STARTUP_LOCATION_OPTIONS,
  userLocationGeojson,
  zoomForAccuracy
} from "../src/ui/location";

describe("device location helpers", () => {
  it("normalizes browser geolocation fixes for the map", () => {
    const fix = fixFromPosition({
      coords: {
        latitude: 37.7694,
        longitude: -122.4862,
        accuracy: 7.4,
        altitude: null,
        altitudeAccuracy: null,
        heading: 180,
        speed: 1.2
      },
      timestamp: 1234
    } as GeolocationPosition);

    expect(fix.lat).toBe(37.7694);
    expect(fix.lon).toBe(-122.4862);
    expect(fix.accuracy_m).toBe(7.4);
    expect(isPreciseLocation(fix)).toBe(true);
    expect(accuracyLabel(fix.accuracy_m)).toBe("7.4 m accuracy");
  });

  it("builds a point marker and accuracy ring", () => {
    const fix = { lat: 37.7694, lon: -122.4862, accuracy_m: 12, heading_deg: null, speed_mps: null, timestamp_ms: 1 };
    const point = userLocationGeojson(fix);
    const circle = accuracyCircleGeojson(fix, 24);

    expect(point.features).toHaveLength(1);
    expect(point.features[0].geometry.coordinates).toEqual([-122.4862, 37.7694]);
    expect(circle.features).toHaveLength(1);
    expect(circle.features[0].geometry.coordinates[0].length).toBe(25);
  });

  it("uses tighter zoom for precise GPS fixes", () => {
    expect(zoomForAccuracy(5)).toBeGreaterThan(zoomForAccuracy(300));
    expect(zoomForAccuracy(20)).toBeGreaterThanOrEqual(18);
  });

  it("starts new designs at a recent device fix without hiding saved missions", () => {
    const state = createDefaultState();
    expect(shouldAutoLocate(state)).toBe(true);
    state.polygon.push({ lat: 37.7694, lon: -122.4862, alt_m: 70 });
    expect(shouldAutoLocate(state)).toBe(false);
    state.polygon = [];
    state.drawing.kind = "polygon";
    expect(shouldAutoLocate(state)).toBe(false);
    expect(STARTUP_LOCATION_OPTIONS.maximumAge).toBe(300000);
    expect(STARTUP_LOCATION_OPTIONS.enableHighAccuracy).toBe(false);
    expect(STARTUP_LOCATION_OPTIONS.timeout).toBe(10000);
  });

  it("explains secure-context and Android precise-location blockers", () => {
    expect(locationUnavailableMessage(null, false)).toMatch(/HTTPS or localhost/);
    expect(locationUnavailableMessage({ code: 1 }, true)).toMatch(/Precise location on Android/);
    expect(locationUnavailableMessage({ code: 3 }, true)).toMatch(/timed out/i);
  });
});
