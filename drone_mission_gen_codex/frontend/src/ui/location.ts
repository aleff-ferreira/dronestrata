import type { FeatureCollection, Point, Polygon } from "geojson";
import type { MissionState } from "../core/models";

export interface UserLocationFix {
  lat: number;
  lon: number;
  accuracy_m: number;
  heading_deg: number | null;
  speed_mps: number | null;
  timestamp_ms: number;
}

export const STARTUP_LOCATION_OPTIONS: Readonly<PositionOptions> = {
  enableHighAccuracy: false,
  timeout: 10000,
  maximumAge: 300000
};

type LocationAwareMissionState = Pick<MissionState, "polygon" | "centerline" | "manualPoints" | "poi" | "drawing">;

export function shouldAutoLocate(state: LocationAwareMissionState): boolean {
  return !(
    state.polygon.length
    || state.centerline.length
    || state.manualPoints.length
    || state.poi
    || state.drawing.kind
  );
}

export function fixFromPosition(position: GeolocationPosition): UserLocationFix {
  return {
    lat: position.coords.latitude,
    lon: position.coords.longitude,
    accuracy_m: position.coords.accuracy,
    heading_deg: position.coords.heading,
    speed_mps: position.coords.speed,
    timestamp_ms: position.timestamp
  };
}

export function zoomForAccuracy(accuracyM: number): number {
  if (!Number.isFinite(accuracyM) || accuracyM <= 0) return 17;
  if (accuracyM <= 8) return 19;
  if (accuracyM <= 20) return 18.5;
  if (accuracyM <= 60) return 18;
  if (accuracyM <= 150) return 17;
  if (accuracyM <= 500) return 16;
  return 15;
}

export function accuracyLabel(accuracyM: number): string {
  if (!Number.isFinite(accuracyM) || accuracyM <= 0) return "accuracy unknown";
  if (accuracyM < 10) return `${accuracyM.toFixed(1)} m accuracy`;
  return `${Math.round(accuracyM)} m accuracy`;
}

export function isPreciseLocation(fix: UserLocationFix, thresholdM = 25): boolean {
  return Number.isFinite(fix.accuracy_m) && fix.accuracy_m <= thresholdM;
}

export function userLocationGeojson(fix: UserLocationFix | null): FeatureCollection<Point> {
  if (!fix) return { type: "FeatureCollection", features: [] };
  return {
    type: "FeatureCollection",
    features: [
      {
        type: "Feature",
        properties: {
          accuracy_m: fix.accuracy_m,
          heading_deg: fix.heading_deg,
          speed_mps: fix.speed_mps,
          timestamp_ms: fix.timestamp_ms
        },
        geometry: { type: "Point", coordinates: [fix.lon, fix.lat] }
      }
    ]
  };
}

export function accuracyCircleGeojson(fix: UserLocationFix | null, steps = 72): FeatureCollection<Polygon> {
  if (!fix || !Number.isFinite(fix.accuracy_m) || fix.accuracy_m <= 0) {
    return { type: "FeatureCollection", features: [] };
  }
  const latRad = toRad(fix.lat);
  const earthRadiusM = 6371008.8;
  const angular = fix.accuracy_m / earthRadiusM;
  const coords: [number, number][] = [];
  const safeSteps = Math.max(16, steps);
  for (let i = 0; i <= safeSteps; i += 1) {
    const bearing = (2 * Math.PI * i) / safeSteps;
    const lat2 = Math.asin(
      Math.sin(latRad) * Math.cos(angular) +
      Math.cos(latRad) * Math.sin(angular) * Math.cos(bearing)
    );
    const lon2 = toRad(fix.lon) + Math.atan2(
      Math.sin(bearing) * Math.sin(angular) * Math.cos(latRad),
      Math.cos(angular) - Math.sin(latRad) * Math.sin(lat2)
    );
    coords.push([normalizeLon(toDeg(lon2)), toDeg(lat2)]);
  }
  return {
    type: "FeatureCollection",
    features: [
      {
        type: "Feature",
        properties: { accuracy_m: fix.accuracy_m },
        geometry: { type: "Polygon", coordinates: [coords] }
      }
    ]
  };
}

export function locationUnavailableMessage(error: GeolocationPositionError | { code?: number; message?: string } | null, secureContext: boolean): string {
  if (!secureContext) {
    return "Precise location needs HTTPS or localhost. On Android, open dronestrata through a secure URL before using GPS.";
  }
  if (!error) return "Could not get your current location.";
  if (error.code === 1) {
    return "Location permission is blocked. Allow location for this site and enable Precise location on Android.";
  }
  if (error.code === 2) {
    return "The device could not determine a position. Move outdoors or enable Wi-Fi/GPS location services.";
  }
  if (error.code === 3) {
    return "Location timed out. Try again with GPS enabled and a clearer sky view.";
  }
  return error.message || "Could not get your current location.";
}

function toRad(value: number): number {
  return value * Math.PI / 180;
}

function toDeg(value: number): number {
  return value * 180 / Math.PI;
}

function normalizeLon(value: number): number {
  return ((((value + 180) % 360) + 360) % 360) - 180;
}
