import type { CameraSpec, PhotogrammetryStats } from "./models";

export function gsdCmPx(camera: CameraSpec, altitudeM: number): number {
  return (altitudeM * camera.sensor_width_mm * 100) / (camera.focal_length_mm * camera.image_width_px);
}

export function footprintM(camera: CameraSpec, altitudeM: number): { width: number; height: number } {
  return {
    width: altitudeM * camera.sensor_width_mm / camera.focal_length_mm,
    height: altitudeM * camera.sensor_height_mm / camera.focal_length_mm
  };
}

export function computeStats(params: {
  camera: CameraSpec;
  altitudeM: number;
  speedMps: number;
  frontalOverlap: number;
  sideOverlap: number;
  distanceM: number;
  waypointCount: number;
  batteryCapacityMin: number;
  reservePercent: number;
  captureMethod?: "interval" | "waypoint" | "simulate";
  photoIntervalSec?: number;
}): PhotogrammetryStats {
  const footprint = footprintM(params.camera, params.altitudeM);
  const lineSpacing = footprint.width * Math.max(0.01, 1 - params.sideOverlap);
  const triggerSpacing = footprint.height * Math.max(0.01, 1 - params.frontalOverlap);
  const intervalSpacing = params.speedMps * Math.max(0.5, params.photoIntervalSec ?? 2);
  const captureSpacing = params.captureMethod === "interval" ? intervalSpacing : triggerSpacing;
  const captureInterval = captureSpacing / Math.max(0.1, params.speedMps);
  const estimatedFlightTime = params.distanceM / Math.max(0.1, params.speedMps) / 60;
  const usableTime = Math.max(1, params.batteryCapacityMin * (1 - params.reservePercent / 100));
  const batterySegments = Math.max(1, Math.ceil(estimatedFlightTime / usableTime));
  const margin = Math.max(-100, ((usableTime - estimatedFlightTime / batterySegments) / usableTime) * 100);
  const overlapQuality = params.frontalOverlap >= 0.75 && params.sideOverlap >= 0.70 && captureSpacing <= footprint.height
    ? "good"
    : params.frontalOverlap >= 0.68 && params.sideOverlap >= 0.62
      ? "warn"
      : "bad";
  const imageCount = Math.max(params.waypointCount, Math.ceil(params.distanceM / Math.max(1, captureSpacing)));
  return {
    gsd_cm_px: gsdCmPx(params.camera, params.altitudeM),
    footprint_width_m: footprint.width,
    footprint_height_m: footprint.height,
    line_spacing_m: lineSpacing,
    trigger_spacing_m: triggerSpacing,
    capture_spacing_m: captureSpacing,
    capture_interval_sec: captureInterval,
    memory_estimate_mb: imageCount * 8,
    overlap_quality: overlapQuality,
    estimated_image_count: imageCount,
    estimated_flight_time_min: estimatedFlightTime,
    estimated_distance_m: params.distanceM,
    battery_segments: batterySegments,
    battery_margin_percent: margin
  };
}
