import { haversineM, pathDistanceM, polygonAreaM2, polygonSelfIntersects } from "./geo";
import { effectiveMissionDistanceLimitM } from "./distancePolicy";
import { isEvidenceOptimizedMissionSource } from "./mission";
import type { IssueCategory, MissionPlan, MissionState, ValidationIssue, ValidationReport } from "./models";
import {
  activeCaptureSpacingM,
  automaticWpmlShutterAllowed,
  captureQuality,
  imageFootprint,
  isMappingMission,
  photoActionStrategyForMission,
  recommendedCaptureMethod,
  waypointPhotoActionsVerified
} from "./capture";

function makeIssue(
  state: MissionState,
  severity: "error" | "warning" | "info",
  code: string,
  message: string,
  waypoint_index?: number,
  category?: IssueCategory,
  solution?: string,
  consequence?: string
): ValidationIssue {
  const issueCategory = category ?? (severity === "error" ? "blocking" : severity === "warning" ? "pilot_review" : "ready");
  const acknowledgementId = issueCategory === "pilot_review" ? code : null;
  const reviewed = acknowledgementId ? Boolean(state.acknowledgements[acknowledgementId]) : false;
  return {
    severity,
    category: issueCategory,
    code,
    message,
    waypoint_index,
    acknowledgement_id: acknowledgementId,
    reviewed,
    solution,
    consequence
  };
}

export function validateLocal(mission: MissionPlan, state: MissionState): ValidationReport {
  const issues: ValidationIssue[] = [];
  const profile = state.profile;
  const settings = mission.settings;
  const evidenceOptimized = isEvidenceOptimizedMissionSource(mission.source);
  const limitsConfirmed = Boolean(profile?.verified);
  const maxWaypoints = limitsConfirmed ? profile?.max_waypoints ?? 200 : 200;
  const minSpeed = limitsConfirmed ? profile?.min_speed_mps ?? 1 : 1;
  const maxSpeed = limitsConfirmed ? profile?.max_speed_mps ?? 10 : 10;
  const minAlt = Math.max(settings.min_safe_altitude_m, limitsConfirmed ? profile?.min_altitude_m ?? 20 : 20);
  const maxAlt = Math.min(settings.max_regulatory_altitude_m, limitsConfirmed ? profile?.max_regulatory_altitude_m ?? settings.max_regulatory_altitude_m : settings.max_regulatory_altitude_m);

  const issue = (
    severity: "error" | "warning" | "info",
    code: string,
    message: string,
    waypoint_index?: number,
    category?: IssueCategory,
    solution?: string,
    consequence?: string
  ) => makeIssue(state, severity, code, message, waypoint_index, category, solution, consequence);

  if (!state.waypointReport) issues.push(issue("error", "missing-waypoint-folder", "Analyze the DJI Fly waypoint folder before flyable export.", undefined, "blocking", "Analyze the full waypoint folder or a zip copy.", "Without folder evidence the exported KMZ may not match this DJI Fly environment."));
  if (state.waypointReport && !state.waypointReport.compatibility.profile_verified) issues.push(issue("error", "waypoint-folder-incomplete", "Waypoint folder analysis did not find enough evidence to verify this profile.", undefined, "blocking", "Create a tiny DJI Fly waypoint mission, save it, then analyze the folder again.", "Capabilities alone do not prove the KMZ mission structure."));
  if (!state.placeholder) issues.push(issue("error", "missing-placeholder-kmz", "Import a DJI Fly-created Mini 5 Pro placeholder KMZ before flyable export.", undefined, "blocking", "Create and save a small waypoint mission in DJI Fly, then analyze the waypoint folder.", "The replacement workflow needs a target placeholder from this controller."));
  if (!profile?.verified) issues.push(issue("error", "unverified-drone-profile", "Mini 5 Pro profile is not verified from this DJI Fly/controller environment.", undefined, "blocking", "Analyze the waypoint folder from the controller you will fly with.", "Unverified enum/profile values can create a KMZ DJI Fly rejects."));
  if (!profile?.verified_sample_hashes?.length) issues.push(issue("error", "missing-profile-sample-hash", "Profile does not contain a verified placeholder KMZ hash.", undefined, "blocking", "Analyze a DJI Fly-created placeholder so the app can record a fingerprint.", "The export cannot be audited against a known-good sample."));
  if (!state.preflight.sameController) issues.push(issue("warning", "same-controller-unconfirmed", "Confirm this folder came from the same Mini 5 Pro/controller environment.", undefined, "pilot_review", "Use the same controller/phone DJI Fly waypoint folder for verification and export.", "Mixing controller profiles can lead to unsupported actions or rejected imports."));
  if (isMappingMission(state.missionType)) {
    if (!state.settings.capture_mode) {
      issues.push(issue("warning", "capture-plan-missing", "Define whether this mission will take photos, record video, or fly without camera actions.", undefined, "pilot_review", "Pick Take photos for orthomosaic, Record video, No camera action, or Expert custom actions.", "A mapping flight without a clear capture plan may fly successfully but not produce useful imagery."));
    }
    if (state.settings.capture_mode === "none" || state.settings.capture_mode === "video") {
      issues.push(issue("warning", "mapping-capture-disabled", "Mapping missions need overlapping photos before they are orthomosaic-ready.", undefined, "pilot_review", "Switch to Take photos for orthomosaic unless this is only a navigation rehearsal.", "Video or no camera action will not provide systematic still photos for orthomosaic stitching."));
    }
  }
  if (state.settings.capture_mode === "orthomosaic") {
    const camera = state.profile?.camera ?? state.camera;
    const quality = captureQuality(state, camera, mission.source);
    const fp = imageFootprint(camera, settings.altitude_m);
    const spacing = activeCaptureSpacingM(camera, state);
    if (settings.frontal_overlap < 0.75 || settings.side_overlap < 0.70) {
      if (evidenceOptimized) {
        // The optimizer verified this overlap against per-cell acquisition
        // constraints; recommending the overlap preset here would silently
        // destroy the manifest binding, so report a neutral notice instead.
        issues.push(issue("info", "evidence-optimized-overlap", "Reduced overlap is evidence-checked by the acquisition optimizer; reconstruction QA still decides the delivered tier.", undefined, "ready"));
      } else {
        issues.push(issue("warning", "orthomosaic-overlap-too-low", "Overlap is too low for a reliable orthomosaic.", undefined, "pilot_review", "Apply the orthomosaic-safe overlap preset or increase front/side overlap.", "Low overlap can create gaps or weak stitching even if the KMZ file is valid."));
      }
    }
    if (settings.speed_mps > 6) {
      issues.push(issue("warning", "photo-speed-too-high", "Flight speed is high for sharp mapping photos.", undefined, "pilot_review", "Use the photo-safe speed preset or reduce speed in wind.", "Fast flight can cause blur and inconsistent intervals."));
    }
    if (settings.gimbal_pitch_deg > -80) {
      issues.push(issue("warning", "orthomosaic-gimbal-not-nadir", "Orthomosaic photos need the camera pointed close to straight down.", undefined, "pilot_review", "Set the gimbal to nadir for normal orthomosaics.", "Angled images are usually weaker for flat orthophoto products."));
    }
    if (spacing > fp.height) {
      issues.push(issue("warning", "capture-spacing-gap-risk", "Capture spacing is larger than the image footprint.", undefined, "pilot_review", "Decrease interval, slow down, or increase overlap.", "Gaps may appear between photos."));
    }
    if (quality.status === "bad" && !issues.some((i) => i.code === "orthomosaic-overlap-too-low")) {
      issues.push(issue("warning", "capture-quality-review", quality.reasons[0] ?? "Photo capture plan needs review.", undefined, "pilot_review", "Review the photo capture card and apply a suitable preset.", "The route can export, but the imagery may not support the intended photogrammetry result."));
    }
    if (state.settings.capture_method === "waypoint" && !waypointPhotoActionsVerified(state)) {
      issues.push(issue("warning", "takephoto-unverified-automatic", "Automatic WPML shutter actions are selected without takePhoto evidence from imported DJI Fly files.", undefined, "ready", "Inspect the exported mission in DJI Fly and confirm the Take Photo actions are visible before flight, or use Manual DJI Fly interval shooting.", "The KMZ will contain official WPML takePhoto action groups, but this imported profile did not include a local DJI Fly sample proving that action."));
    }
    const strategy = photoActionStrategyForMission(mission, state, camera);
    if (strategy.key === "blocked_too_many") {
      issues.push(issue("error", "automatic-capture-too-many-waypoints", `Automatic stop-and-shoot would need ${strategy.capturePointCount} capture waypoints; the profile limit is ${strategy.maxWaypoints}.`, undefined, "blocking", "Use manual interval shooting, lower overlap, raise altitude, split the mission, or map a smaller area.", "DJI Fly can reject routes over the waypoint limit."));
    }
    if (strategy.key === "segmented_wpml_stop_and_shoot") {
      issues.push(issue(
        "warning",
        "automatic-capture-segmented-mission-set",
        `Automatic photo capture will be exported as ${strategy.segmentCount ?? 1} DJI Fly mission files so each stays below the ${strategy.maxWaypoints}-waypoint limit.`,
        undefined,
        "ready",
        "Export the segmented mission package, fly the parts in order, and process all photos together as one orthomosaic.",
        "DJI Fly may reject a single over-limit mission, so DroneStrata packages multiple compatible missions instead."
      ));
    }
    if (state.settings.capture_method === "interval") {
      issues.push(issue(
        "warning",
        "manual-interval-start-required",
        `This KMZ does not start the camera automatically. Start DJI Fly interval shooting manually at ${state.settings.photo_interval_sec.toFixed(1)} s before running the waypoint mission.`,
        undefined,
        "pilot_review",
        "In DJI Fly, choose Photo mode, set timed/interval capture to the planned interval, confirm storage/free space, start interval shooting, then start the waypoint mission.",
        "If interval shooting is not started manually, the drone can fly the route perfectly and save zero photos."
      ));
    }
  }
  if (settings.rc_lost_action !== "goBack") issues.push(issue("warning", "unsafe-signal-loss-action", "Signal-loss action is not Return-to-Home.", undefined, "pilot_review", "Set signal loss to Return-to-Home unless you deliberately want another DJI Fly behavior.", "Hover or land-on-loss may be unsafe depending on terrain, people, and battery."));
  if (!Number.isFinite(settings.rth_height_m) || settings.rth_height_m <= 0) issues.push(issue("error", "missing-rth-altitude", "RTH altitude is required.", undefined, "blocking", "Set a positive Return-to-Home altitude.", "A missing or invalid RTH altitude can make the mission file unsafe to interpret."));
  if (settings.rth_height_m < minAlt) issues.push(issue("error", "rth-altitude-too-low", "RTH altitude is below minimum safe altitude.", undefined, "blocking", "Raise RTH above the minimum configured safe altitude.", "The planned safety altitude is outside the accepted planner range."));
  if (settings.rth_height_m > maxAlt) issues.push(issue("error", "rth-altitude-over-limit", "RTH altitude exceeds the configured altitude limit.", undefined, "blocking", "Lower RTH below the verified or regulatory ceiling.", "Values outside accepted altitude limits can be rejected or unsafe."));

  if ((state.missionType === "polygon_grid" || state.missionType === "crosshatch_grid" || state.missionType === "oblique_scan") && state.polygon.length < 3) {
    issues.push(issue("error", "malformed-polygon", "Draw at least three polygon vertices.", undefined, "blocking", "Draw or import a valid polygon.", "A grid cannot be generated without an area."));
  }
  if (state.polygon.length >= 3 && polygonAreaM2(state.polygon) < 25) issues.push(issue("error", "polygon-too-small", "Polygon area is too small for a safe mapping grid.", undefined, "blocking", "Draw a larger area or use manual waypoints.", "Very small grids produce unstable or ambiguous route geometry."));
  if (state.polygon.length >= 4 && polygonSelfIntersects(state.polygon)) issues.push(issue("error", "polygon-self-intersection", "Polygon self-intersects; edit vertices before export.", undefined, "blocking", "Move vertices so the polygon outline does not cross itself.", "Self-intersecting polygons generate invalid grid geometry."));
  if ((state.missionType === "manual" || state.missionType === "repeatable_monitoring") && mission.waypoints.length < 2) issues.push(issue("error", "too-few-waypoints", "Manual missions require at least two waypoints.", undefined, "blocking", "Add at least two points.", "A structurally useful route needs a start and destination."));
  const segmentedWaypointPhotos = mission.settings.photo_action_strategy === "segmented_wpml_stop_and_shoot";
  if (mission.waypoints.length > maxWaypoints && !segmentedWaypointPhotos) {
    issues.push(issue("error", "too-many-waypoints", `Mission has ${mission.waypoints.length} waypoints; profile limit is ${maxWaypoints}.`, undefined, "blocking", "Reduce overlap, raise altitude, or split the mission.", "DJI Fly can reject over-limit routes."));
  }
  // Deliberate policy: the former fixed 5 km pre-verification conservatism was
  // replaced by the equipment ceiling with provenance (Mini 5 Pro transmission
  // ceiling minus margin, or a reviewed lower configured limit). A null
  // profile therefore gets the equipment ceiling, not 5 km; the backend
  // validator remains authoritative at export time.
  const maxDistance = effectiveMissionDistanceLimitM(profile);
  const missionDistance = pathDistanceM(mission.waypoints.map((wp) => wp.point));
  if (missionDistance > maxDistance) {
    issues.push(issue("error", "mission-distance-limit", `Mission path is ${Math.round(missionDistance)} m; effective equipment/profile limit is ${Math.round(maxDistance)} m.`, undefined, "blocking", "Split the mission, shrink the area, raise altitude to shorten the route, or configure a reviewed lower operational limit.", "Routes beyond the equipment ceiling or configured lower limit can exceed battery, return, and signal margins."));
  }

  mission.waypoints.forEach((wp, index) => {
    const p = wp.point;
    if (![p.lat, p.lon, wp.altitude_m, wp.speed_mps].every(Number.isFinite)) issues.push(issue("error", "nan-values", "Waypoint contains NaN or infinite values.", index, "blocking", "Rebuild or redraw the affected route.", "Invalid numbers cannot be serialized safely."));
    if (p.lat < -90 || p.lat > 90 || p.lon < -180 || p.lon > 180) issues.push(issue("error", "invalid-coordinate", "Waypoint is outside WGS84 coordinate bounds.", index, "blocking", "Redraw the route within valid latitude/longitude bounds.", "DJI Fly cannot use out-of-range coordinates."));
    if (wp.altitude_m < minAlt) issues.push(issue("error", "altitude-below-safe-minimum", `Waypoint altitude is below ${minAlt.toFixed(1)} m.`, index, "blocking", "Raise mission altitude or lower the configured minimum after review.", "The waypoint is outside the accepted altitude range."));
    if (wp.altitude_m > maxAlt) issues.push(issue("error", "altitude-over-limit", `Waypoint altitude exceeds ${maxAlt.toFixed(1)} m.`, index, "blocking", "Lower mission altitude below the verified/regulatory ceiling.", "The waypoint is outside accepted altitude limits."));
    if (wp.speed_mps < minSpeed || wp.speed_mps > maxSpeed) issues.push(issue("error", "illegal-speed", `Waypoint speed must be ${minSpeed}-${maxSpeed} m/s.`, index, "blocking", "Set speed inside the verified DJI Fly range.", "DJI Fly can reject or clamp out-of-range speeds."));
    if (wp.photo && !automaticWpmlShutterAllowed(state)) issues.push(issue("error", "unsupported-camera-action", "Waypoint photo actions are present, but automatic WPML shutter capture is not selected.", index, "blocking", "Select Automatic WPML shutter actions or remove waypoint photo flags.", "The mission would contain photo waypoints without the matching capture method."));
  });

  for (let i = 1; i < mission.waypoints.length; i += 1) {
    const d = haversineM(mission.waypoints[i - 1].point, mission.waypoints[i].point);
    if (d < 0.5) issues.push(issue("error", "duplicate-or-short-segment", "Adjacent waypoints are too close together.", i, "blocking", "Move or remove duplicate points.", "Very short segments can create invalid or unstable route geometry."));
  }

  if (settings.wind_risk === "high") issues.push(issue("warning", "high-wind-risk", "High wind risk selected; reduce area, speed, or postpone.", undefined, "pilot_review", "Lower the wind-risk setting only after checking the forecast, or reduce the mission.", "Wind reduces battery margin and image sharpness."));
  if ((mission.stats?.battery_margin_percent ?? 100) < 25) issues.push(issue("warning", "poor-battery-margin", "Estimated battery margin is below 25%.", undefined, "pilot_review", "Reduce area, raise altitude, slow in wind, or plan a battery swap.", "Low reserve leaves less room for return, gusts, and delays."));
  if ((mission.stats?.battery_segments ?? 1) > 1) issues.push(issue("warning", "mission-split-required", "Mission likely requires multiple batteries/sub-missions.", undefined, "pilot_review", "Split the route and plan a safe landing/swap point.", "DJI Fly may not resume automatically after a battery swap."));
  // Evidence-optimized overlap already carries its own neutral notice above;
  // the preset recommendation would silently destroy the manifest binding.
  if (!evidenceOptimized && (settings.frontal_overlap < 0.7 || settings.side_overlap < 0.65)) issues.push(issue("warning", "low-overlap", "Overlap is low for photogrammetry, forest canopy, or agroforestry mapping.", undefined, "pilot_review", "Use the orthomosaic-safe overlap preset.", "The mission can fly, but outputs may fail to stitch."));
  if (!state.preflight.airspace) issues.push(issue("warning", "airspace-not-checked", "Geofence, controlled airspace, and weather have not been checked.", undefined, "pilot_review", "Check airspace, DJI geofence status, NOTAMs, weather, and visibility.", "The file may be valid even when the flight is not legal or safe."));
  if (!state.preflight.terrain) issues.push(issue("warning", "terrain-uncertainty", "DEM is absent; terrain clearance must be manually verified.", undefined, "pilot_review", "Check terrain and obstacle clearance manually before flight.", "Relative altitude does not follow terrain."));
  if (!state.preflight.battery) issues.push(issue("warning", "battery-plan-unconfirmed", "Battery plan is not confirmed.", undefined, "pilot_review", "Confirm battery state, reserve, and any swap plan.", "Unexpected wind or delays can consume reserve quickly."));
  if (!state.preflight.bench) issues.push(issue("warning", "bench-test-missing", "Props-off bench validation is not checked.", undefined, "pilot_review", "Load the mission in DJI Fly with props off and inspect every setting.", "A bench check catches import and preview surprises before field use."));
  if (!state.pilotAuthorityConfirmed) issues.push(issue("warning", "pilot-authority-missing", "Pilot authority and final responsibility confirmation is not complete.", undefined, "pilot_review", "Confirm you are responsible for airspace, weather, visibility, obstacles, terrain, regulations, battery margin, and DJI Fly behavior.", "The software assists planning only; the pilot makes the go/no-go decision."));
  issues.push(issue("warning", "android-file-access-friction", "Android scoped storage may prevent direct file replacement; use DJI Fly import/placeholder workflow.", undefined, "pilot_review", "Use USB, microSD/file manager, or a zipped waypoint directory workflow.", "The waypoint folder may be hidden or DJI Fly may keep showing an older preview until reopened."));
  if (!settings.obstacle_avoidance_confirmed || !settings.obstacle_avoidance_encoded) {
    issues.push(issue("warning", "obstacle-avoidance-unverified", "Obstacle avoidance must be set or checked in DJI Fly before takeoff.", undefined, "pilot_review", "Choose Bypass, Brake, or Off in DJI Fly only if supported, then mark it checked here.", "This planner does not confidently encode obstacle-avoidance behavior into the KMZ."));
  }
  if (settings.obstacle_avoidance_mode === "off") {
    issues.push(issue("warning", "obstacle-avoidance-off", "Obstacle avoidance is set to Off.", undefined, "pilot_review", "Use Off only after a deliberate field decision and maintain manual clearance.", "Obstacle sensing does not replace VLOS; Off removes automated avoidance support."));
  }

  return {
    ok: !issues.some((item) => (item.category ?? (item.severity === "error" ? "blocking" : "pilot_review")) === "blocking"),
    issues,
    dangerous_assumptions: [
      "Terrain elevation data are unavailable in this vertical slice; mission is not terrain-following.",
      "Geofence/airspace status is not checked locally.",
      "Automatic WPML takePhoto export is allowed when selected; absent local takePhoto evidence is reported as a warning, not a blocker.",
      "Takeoff point controls all relative altitudes.",
      "Pilot remains responsible for legal compliance and go/no-go decisions."
    ],
    stats: mission.stats
  };
}
