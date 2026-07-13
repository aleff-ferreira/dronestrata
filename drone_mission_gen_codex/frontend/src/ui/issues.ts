import type { MissionState, ValidationIssue, ValidationReport } from "../core/models";

export type ReadinessState = "good" | "warn" | "bad";

export interface FriendlyIssue {
  id: string;
  severity: "bad" | "warn" | "good";
  title: string;
  detail: string;
  why: string;
  actions: { label: string; action: string }[];
  raw: ValidationIssue | null;
}

const TRANSLATIONS: Record<string, Omit<FriendlyIssue, "id" | "raw">> = {
  "missing-placeholder-kmz": {
    severity: "bad",
    title: "Import a DJI Fly placeholder mission",
    detail: "Create a tiny placeholder mission in DJI Fly on your Mini 5 Pro, export the .kmz, then import it here. This is required so the generated mission stays compatible with your exact DJI Fly version.",
    why: "DJI Fly versions differ in how they store waypoints. Reusing a placeholder ensures the export schema matches the controller you actually fly with.",
    actions: [{ label: "Import placeholder", action: "import-placeholder" }]
  },
  "unverified-drone-profile": {
    severity: "bad",
    title: "Drone profile not verified yet",
    detail: "The Mini 5 Pro profile has not been verified against a placeholder from your controller. Open the placeholder you imported to verify it.",
    why: "Profiles capture safe limits (speed, altitude, action support). An unverified profile is treated as untrusted.",
    actions: [{ label: "Open profile", action: "open-profile" }]
  },
  "missing-profile-sample-hash": {
    severity: "bad",
    title: "Profile is missing a verified sample fingerprint",
    detail: "The profile must record the SHA-256 of a known-good placeholder. Re-derive your profile after importing a placeholder created by the same DJI Fly version.",
    why: "Hash matching prevents accidentally exporting against a profile that doesn't fit your DJI Fly build.",
    actions: [{ label: "How to derive", action: "learn-profile" }]
  },
  "unsafe-signal-loss-action": {
    severity: "bad",
    title: "Set signal-loss action to Return-to-Home",
    detail: "Export requires the RC signal-loss behavior to be Return-to-Home so the drone always comes back if the link drops.",
    why: "Hovering or landing on signal loss can leave the aircraft in an unsafe location.",
    actions: [{ label: "Set RTH on signal loss", action: "set-rc-rth" }]
  },
  "missing-rth-altitude": {
    severity: "bad",
    title: "Set a Return-to-Home altitude",
    detail: "RTH altitude is empty. Pick a value above the highest obstacle along the route.",
    why: "Without an RTH altitude, the drone cannot safely climb above obstacles before returning.",
    actions: [{ label: "Set safe altitude", action: "focus-rth" }]
  },
  "rth-altitude-too-low": {
    severity: "bad",
    title: "RTH altitude is below the safe minimum",
    detail: "Raise the Return-to-Home altitude above your minimum safe altitude.",
    why: "Returning low risks colliding with trees, buildings, or terrain.",
    actions: [{ label: "Raise RTH", action: "focus-rth" }]
  },
  "rth-altitude-over-limit": {
    severity: "bad",
    title: "RTH altitude exceeds the regulatory ceiling",
    detail: "Lower the Return-to-Home altitude below the maximum allowed altitude.",
    why: "Most jurisdictions cap drone altitude (often 120 m AGL).",
    actions: [{ label: "Lower RTH", action: "focus-rth" }]
  },
  "malformed-polygon": {
    severity: "bad",
    title: "Draw a mapping area first",
    detail: "Click on the map to add at least three corners, then double-click to finish.",
    why: "A grid mission needs a polygon to fill.",
    actions: [{ label: "Start drawing", action: "start-draw-polygon" }]
  },
  "polygon-too-small": {
    severity: "bad",
    title: "Mapping area is too small",
    detail: "Drag the corners outwards or draw a larger area. A safe mapping mission needs at least 25 m².",
    why: "Below this size the drone cannot stabilize between waypoints safely.",
    actions: [{ label: "Edit area", action: "edit-polygon" }]
  },
  "polygon-self-intersection": {
    severity: "bad",
    title: "Mapping area crosses itself",
    detail: "Drag the offending corner so the outline does not loop over itself.",
    why: "Self-intersecting polygons produce ambiguous flight paths.",
    actions: [{ label: "Edit area", action: "edit-polygon" }]
  },
  "too-few-waypoints": {
    severity: "bad",
    title: "Add more waypoints",
    detail: "Manual missions need at least two points along the path.",
    why: "A single point is a hover, not a route.",
    actions: [{ label: "Continue drawing", action: "edit-polygon" }]
  },
  "too-many-waypoints": {
    severity: "bad",
    title: "Mission has too many waypoints",
    detail: "Reduce overlap, increase altitude, or split the area into multiple flights.",
    why: "DJI Fly imposes a per-mission waypoint cap.",
    actions: [{ label: "Lower overlap", action: "focus-overlap" }]
  },
  "altitude-below-safe-minimum": {
    severity: "bad",
    title: "Some waypoints are below the safe altitude",
    detail: "Raise mission altitude above your minimum safe altitude.",
    why: "Flying low risks obstacle and terrain collisions.",
    actions: [{ label: "Raise altitude", action: "focus-altitude" }]
  },
  "altitude-over-limit": {
    severity: "bad",
    title: "Some waypoints are above the legal ceiling",
    detail: "Lower the mission altitude below the regulatory limit.",
    why: "Many jurisdictions cap drone altitude (often 120 m AGL).",
    actions: [{ label: "Lower altitude", action: "focus-altitude" }]
  },
  "illegal-speed": {
    severity: "bad",
    title: "Speed is outside the safe range",
    detail: "Adjust the speed slider into the supported range for the Mini 5 Pro.",
    why: "Speeds outside the rated envelope can fail in DJI Fly or be unsafe.",
    actions: [{ label: "Adjust speed", action: "focus-speed" }]
  },
  "unsupported-camera-action": {
    severity: "bad",
    title: "Camera triggers not yet verified for this profile",
    detail: "Switch to interval shooting in DJI Fly until waypoint photo actions are confirmed working on your hardware.",
    why: "DJI Fly has historically ignored some waypoint camera actions on Mini-class drones.",
    actions: [{ label: "Use interval", action: "use-interval" }]
  },
  "duplicate-or-short-segment": {
    severity: "bad",
    title: "Waypoints are too close together",
    detail: "Drag the offending vertex to space waypoints further apart.",
    why: "Short segments prevent the drone from stabilizing between points.",
    actions: [{ label: "Edit area", action: "edit-polygon" }]
  },
  "nan-values": {
    severity: "bad",
    title: "Coordinates contain invalid values",
    detail: "Re-draw the affected geometry on the map.",
    why: "Non-finite numbers will be rejected by DJI Fly.",
    actions: [{ label: "Edit on map", action: "edit-polygon" }]
  },
  "invalid-coordinate": {
    severity: "bad",
    title: "Coordinates are out of bounds",
    detail: "Re-draw the geometry within the visible map.",
    why: "Latitudes must be -90 to 90 and longitudes -180 to 180.",
    actions: [{ label: "Edit on map", action: "edit-polygon" }]
  },
  "high-wind-risk": {
    severity: "warn",
    title: "High wind risk selected",
    detail: "Consider postponing, slowing the flight, or shrinking the area.",
    why: "Wind shortens battery and reduces image quality.",
    actions: []
  },
  "poor-battery-margin": {
    severity: "warn",
    title: "Battery margin is tight",
    detail: "Reduce the area, increase altitude, or plan a battery swap.",
    why: "Below 25% reserve there's little room for unexpected wind or detours.",
    actions: [{ label: "Raise altitude", action: "focus-altitude" }]
  },
  "mission-split-required": {
    severity: "warn",
    title: "Mission likely needs a battery swap",
    detail: "The estimated time exceeds one battery. Plan a landing pad and continuation point.",
    why: "DJI Fly does not auto-resume across battery swaps.",
    actions: []
  },
  "low-overlap": {
    severity: "warn",
    title: "Photo overlap is low for forest mapping",
    detail: "Bump frontal and side overlap up before flying canopy or agroforestry sites.",
    why: "Dense canopy needs high overlap (≥ 80%) for stable photogrammetry.",
    actions: [{ label: "Raise overlap", action: "focus-overlap" }]
  },
  "airspace-not-checked": {
    severity: "warn",
    title: "Airspace and weather not confirmed",
    detail: "Check controlled airspace, geofences, NOTAMs, and weather, then mark this confirmed.",
    why: "Geofences and weather can ground a flight that's otherwise valid.",
    actions: [{ label: "Mark airspace checked", action: "ack-airspace" }]
  },
  "terrain-uncertainty": {
    severity: "warn",
    title: "Terrain data unavailable",
    detail: "This planner is not terrain-following. Manually verify clearance using your map and local knowledge.",
    why: "Without a DEM the planner cannot adjust altitude to match the ground.",
    actions: [
      { label: "Set safe altitude", action: "focus-altitude" },
      { label: "Mark terrain checked", action: "ack-terrain" }
    ]
  },
  "battery-plan-unconfirmed": {
    severity: "warn",
    title: "Battery plan not confirmed",
    detail: "Confirm batteries are charged and the plan accounts for any required swaps.",
    why: "Most field failures trace back to battery margin.",
    actions: [{ label: "Mark battery checked", action: "ack-battery" }]
  },
  "bench-test-missing": {
    severity: "warn",
    title: "Props-off bench test not done",
    detail: "Open the imported placeholder in DJI Fly with props off to confirm the route loads.",
    why: "Catches schema mismatches before flight.",
    actions: [{ label: "Mark bench done", action: "ack-bench" }]
  },
  "pilot-acceptance-missing": {
    severity: "warn",
    title: "Pilot responsibility not acknowledged",
    detail: "Confirm that you remain the pilot in command and accept responsibility for the flight.",
    why: "This planner only assists; the pilot owns the go/no-go decision.",
    actions: [{ label: "I accept", action: "ack-responsibility" }]
  },
  "dji-fly-action-uncertainty": {
    severity: "warn",
    title: "DJI Fly action behavior needs inspection",
    detail: "Inspect generated waypoint actions in DJI Fly before flight.",
    why: "Action support varies across firmware versions.",
    actions: []
  },
  "android-file-access-friction": {
    severity: "warn",
    title: "Android scoped storage limits direct file access",
    detail: "Import the exported KMZ into DJI Fly using the in-app picker rather than copying to system folders.",
    why: "Modern Android blocks third-party apps from writing into DJI Fly directories.",
    actions: []
  },
  "obstacle-risk": {
    severity: "warn",
    title: "Obstacle avoidance is not encoded",
    detail: "Maintain visual line of sight and verify clear airspace.",
    why: "This tool plans paths only; obstacle avoidance happens on the aircraft.",
    actions: []
  }
};

const ACTION_RESOLVERS = new Set([
  "import-placeholder",
  "open-profile",
  "set-rc-rth",
  "focus-rth",
  "focus-altitude",
  "focus-overlap",
  "focus-speed",
  "use-interval",
  "start-draw-polygon",
  "edit-polygon",
  "ack-airspace",
  "ack-terrain",
  "ack-battery",
  "ack-bench",
  "ack-responsibility",
  "learn-profile"
]);

export function isKnownAction(action: string): boolean {
  return ACTION_RESOLVERS.has(action);
}

export function humanizeIssues(report: ValidationReport, _state: MissionState): FriendlyIssue[] {
  const out: FriendlyIssue[] = [];
  const seen = new Set<string>();
  for (const issue of report.issues) {
    if (seen.has(issue.code)) continue;
    seen.add(issue.code);
    const tpl = TRANSLATIONS[issue.code];
    if (!tpl) {
      out.push({
        id: issue.code,
        severity: issue.severity === "error" ? "bad" : issue.severity === "warning" ? "warn" : "good",
        title: issue.message,
        detail: "",
        why: "",
        actions: [],
        raw: issue
      });
    } else {
      out.push({ id: issue.code, ...tpl, raw: issue });
    }
  }
  return out;
}

export function readinessState(report: ValidationReport, exportReady: boolean): ReadinessState {
  if (exportReady) return "good";
  const hasError = report.issues.some((i) => i.severity === "error");
  return hasError ? "bad" : "warn";
}

export function readinessLabel(state: ReadinessState, exportReady: boolean): string {
  if (exportReady) return "Ready to export";
  if (state === "bad") return "Not ready";
  return "Almost ready";
}

export interface ChecklistItem {
  key: string;
  label: string;
  done: boolean;
}

export function exportChecklist(state: MissionState, hasArea: boolean, hasGrid: boolean): ChecklistItem[] {
  return [
    { key: "area", label: "Draw a mapping area", done: hasArea },
    { key: "grid", label: "Generate the flight path", done: hasGrid },
    { key: "placeholder", label: "Import DJI Fly placeholder KMZ", done: Boolean(state.placeholder) },
    { key: "profile", label: "Verify the Mini 5 Pro profile", done: Boolean(state.profile?.verified) },
    { key: "safety", label: "Complete the safety checklist", done: Object.values(state.preflight).every(Boolean) }
  ];
}
