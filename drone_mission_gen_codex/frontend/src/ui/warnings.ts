import type { MissionState, ValidationIssue, ValidationReport } from "../core/models";

export type WarningSeverity = "bad" | "warn" | "good";
export type CategoryKey = "action" | "review" | "ready";

export interface WizardStep {
  text: string;
  detail?: string;
}

export interface WarningAction {
  label: string;
  action: string;
  primary?: boolean;
}

export interface FriendlyWarning {
  id: string;
  severity: WarningSeverity;
  category: CategoryKey;
  title: string;
  detail: string;
  why: string;
  actions: WarningAction[];
  wizard?: WizardStep[];
  reviewed?: boolean;
  raw: ValidationIssue | null;
}

export interface WarningCategory {
  key: CategoryKey;
  title: string;
  caption: string;
  cards: FriendlyWarning[];
}

const WIZARD_PLACEHOLDER: WizardStep[] = [
  { text: "On your phone, open DJI Fly with the Mini 5 Pro powered on.", detail: "Use the same phone and controller you'll fly with." },
  { text: "Tap Waypoint Flight (or your usual mission mode) and create a tiny test mission with 2–3 waypoints near you." },
  { text: "Save the mission, then export or share its KMZ file.", detail: "Some DJI Fly versions call this 'Send to' or 'Backup KMZ'." },
  { text: "Transfer the KMZ to this device (USB, AirDrop, cloud, email)." },
  { text: "Click Import placeholder here and choose that KMZ.", detail: "We never modify it — we only read its structure to match your DJI Fly version." }
];

const WIZARD_FOLDER: WizardStep[] = [
  { text: "Connect the controller or copied phone storage to this computer." },
  { text: "Find Android/data/dji.go.v5/files/waypoint.", detail: "If Android hides it, zip the waypoint folder with the controller file manager or copy it by USB first." },
  { text: "Click Analyze waypoint folder and choose the whole waypoint folder or the zip copy." },
  { text: "If no KMZ is found, create a tiny waypoint mission in DJI Fly, save it, and import again." }
];

const WIZARD_PROFILE: WizardStep[] = [
  { text: "Click Verify now and drop your DJI Fly placeholder KMZ into the window." },
  { text: "We unzip and read the placeholder locally — your file is never uploaded to a third party." },
  { text: "If the file looks like a Mini 5 Pro waypoint placeholder, we save its fingerprint and mark the profile verified." },
  { text: "Click Use this verified profile when prompted. That's it." }
];

const WIZARD_RTH: WizardStep[] = [
  { text: "Walk or visualize the route between takeoff and the mission area." },
  { text: "Identify the tallest obstacle along that line (trees, buildings, terrain)." },
  { text: "Set RTH altitude at least 10–20 m above that height, but below the legal ceiling." },
  { text: "Confirm in DJI Fly that the same RTH altitude is set on the controller." }
];

const WIZARD_INTERVAL: WizardStep[] = [
  { text: "In this planner, keep capture method set to DJI Fly interval shooting." },
  { text: "Export or simulate the flight path, then open the mission in DJI Fly before takeoff." },
  { text: "In DJI Fly camera settings, choose Photo mode and enable timed/interval shooting.", detail: "Use the interval shown in the Photo capture card." },
  { text: "Start interval shooting before starting the waypoint mission and confirm the shutter is firing." },
  { text: "Stop interval shooting after the mission finishes." }
];

const TRANSLATIONS: Record<string, Omit<FriendlyWarning, "id" | "raw" | "category">> = {
  "missing-waypoint-folder": {
    severity: "bad",
    title: "Analyze the DJI waypoint folder",
    detail: "Choose the full Android/data/dji.go.v5/files/waypoint folder or a zip copy. The app scans saved missions, capability files, and fingerprints locally.",
    why: "A full folder gives stronger evidence than one KMZ: speed limits, gimbal limits, lost-action options, saved mission structure, and repeated WPML fields.",
    actions: [
      { label: "Analyze folder", action: "verify-profile", primary: true },
      { label: "Show me how", action: "wizard:waypoint-folder" }
    ],
    wizard: WIZARD_FOLDER
  },
  "waypoint-folder-incomplete": {
    severity: "bad",
    title: "Waypoint folder looks incomplete",
    detail: "The scan did not find enough local evidence to verify a Mini 5 Pro export profile.",
    why: "Capabilities can define limits, but export compatibility still needs a real DJI Fly waypoint mission KMZ from this environment.",
    actions: [
      { label: "Analyze again", action: "verify-profile", primary: true },
      { label: "Show me how", action: "wizard:waypoint-folder" }
    ],
    wizard: WIZARD_FOLDER
  },
  "missing-placeholder-kmz": {
    severity: "bad",
    title: "Import a DJI Fly placeholder mission",
    detail: "To keep this mission compatible with your Mini 5 Pro and DJI Fly version, first create a tiny test waypoint mission in DJI Fly, save it, then analyze the waypoint folder here.",
    why: "DJI Fly versions store waypoints differently. Reusing your own placeholder ensures the export schema matches the controller you actually fly with.",
    actions: [
      { label: "Analyze waypoint folder", action: "verify-profile", primary: true },
      { label: "Show me how", action: "wizard:placeholder" }
    ],
    wizard: WIZARD_PLACEHOLDER
  },
  "unverified-drone-profile": {
    severity: "bad",
    title: "Drone profile not verified yet",
    detail: "Your Mini 5 Pro profile needs to be checked against a real DJI Fly placeholder from your aircraft and controller. The wizard does this in three clicks — no terminal needed.",
    why: "Profiles capture safe limits (speed, altitude, action support). An unverified profile is treated as untrusted by the export gate.",
    actions: [
      { label: "Analyze folder", action: "verify-profile", primary: true },
      { label: "View detected profile", action: "open-profile" },
      { label: "Show me how", action: "wizard:profile" }
    ],
    wizard: WIZARD_PROFILE
  },
  "missing-profile-sample-hash": {
    severity: "bad",
    title: "Profile is missing a verified sample fingerprint",
    detail: "Drop a DJI Fly placeholder KMZ into the verification wizard and we'll add its fingerprint automatically.",
    why: "Hash matching prevents accidentally exporting against a profile that doesn't fit your DJI Fly build.",
    actions: [
      { label: "Analyze folder", action: "verify-profile", primary: true },
      { label: "Show me how", action: "wizard:profile" }
    ],
    wizard: WIZARD_PROFILE
  },
  "same-controller-unconfirmed": {
    severity: "warn",
    title: "Controller match not confirmed",
    detail: "Confirm the analyzed waypoint folder came from the same controller, DJI Fly app, and Mini 5 Pro environment you will use for export.",
    why: "Mixing profiles from different DJI Fly environments can create missions that import incorrectly or expose unsupported actions.",
    actions: [{ label: "Confirm same controller", action: "ack-same-controller", primary: true }]
  },
  "camera-missing": {
    severity: "warn",
    title: "Camera estimate needs review",
    detail: "The verified DJI Fly profile did not include camera parameters, so overlap, GSD, footprint, and photo-count estimates use the editable camera estimate in this planner.",
    why: "This does not prevent a structurally valid KMZ route, but photogrammetry estimates depend on the camera values being close to the real Mini 5 Pro camera.",
    actions: [
      { label: "Review photo capture", action: "focus-photo-capture", primary: true },
      { label: "Mark reviewed", action: "mark-reviewed:camera-missing" }
    ]
  },
  "pilot-authority-missing": {
    severity: "warn",
    title: "Pilot authority confirmation required",
    detail: "Confirm that this software only assists planning and that the pilot is responsible for airspace, weather, visibility, obstacles, terrain clearance, regulations, battery margin, and DJI Fly behavior before flight.",
    why: "The planner can validate a mission file, but it cannot make the legal or operational go/no-go decision.",
    actions: [{ label: "Confirm pilot authority", action: "confirm-pilot-authority", primary: true }]
  },
  "capture-plan-missing": {
    severity: "bad",
    title: "Choose what the camera should do",
    detail: "Pick Take photos for orthomosaic, Record video, No camera action, or Expert custom actions.",
    why: "A mapping flight is only useful for orthophotos if it captures systematic overlapping photos.",
    actions: [{ label: "Take photos", action: "capture-orthomosaic", primary: true }]
  },
  "mapping-capture-disabled": {
    severity: "bad",
    title: "This mapping mission will not take orthomosaic photos",
    detail: "Switch to overlapping still photos so the flight produces images for orthophoto stitching.",
    why: "Video or no camera action will not provide the systematic overlapping still photos expected by orthomosaic software.",
    actions: [{ label: "Take photos for orthomosaic", action: "capture-orthomosaic", primary: true }]
  },
  "orthomosaic-overlap-too-low": {
    severity: "warn",
    title: "Photo overlap is too low",
    detail: "Use more front and side overlap so neighboring images share enough detail for stitching.",
    why: "Low overlap creates gaps or weak tie points in the orthomosaic.",
    actions: [{ label: "Use orthomosaic-safe overlap", action: "use-safe-overlap", primary: true }]
  },
  "photo-speed-too-high": {
    severity: "warn",
    title: "Flight speed may blur mapping photos",
    detail: "Slow the mission down for sharper photos and more reliable overlap.",
    why: "Fast flight increases motion blur and makes interval timing less forgiving.",
    actions: [{ label: "Use photo-safe speed", action: "use-photo-safe-speed", primary: true }]
  },
  "orthomosaic-gimbal-not-nadir": {
    severity: "warn",
    title: "Camera is not pointed down for orthophotos",
    detail: "Set the gimbal to nadir (-90 degrees) for standard orthomosaic capture.",
    why: "Angled photos are useful for 3D scans, but nadir imagery is the normal basis for orthophotos.",
    actions: [{ label: "Set nadir camera", action: "set-nadir", primary: true }]
  },
  "capture-spacing-gap-risk": {
    severity: "warn",
    title: "Photo spacing may leave gaps",
    detail: "Decrease the interval, slow down, or increase overlap so each photo footprint overlaps the next.",
    why: "If capture spacing is larger than the image footprint, parts of the ground may not be photographed.",
    actions: [
      { label: "Use safe interval", action: "use-safe-photo-interval", primary: true },
      { label: "Use orthomosaic-safe overlap", action: "use-safe-overlap" }
    ]
  },
  "takephoto-unverified-automatic": {
    severity: "warn",
    title: "Automatic shutter actions not seen in imported files",
    detail: "The KMZ will include official WPML Take Photo action groups even though this imported waypoint folder did not contain a DJI Fly takePhoto sample.",
    why: "DJI WPML defines takePhoto actions, but the local folder evidence does not prove this controller profile previously saved one.",
    actions: [
      { label: "Use interval instead", action: "use-interval-capture" }
    ]
  },
  "automatic-capture-too-many-waypoints": {
    severity: "bad",
    title: "Too many automatic photo waypoints",
    detail: "Stop-and-shoot photo capture would exceed the DJI Fly waypoint limit.",
    why: "Automatic shutter actions at every capture point are deterministic, but they are waypoint-heavy. DJI Fly may reject routes over the limit.",
    actions: [
      { label: "Use manual interval shooting", action: "use-interval-capture", primary: true },
      { label: "Use safer overlap", action: "use-safe-overlap" }
    ]
  },
  "automatic-capture-segmented-mission-set": {
    severity: "good",
    title: "Automatic capture will be split",
    detail: "DroneStrata will export several DJI Fly missions with overlapping handoff points so every Take Photo action stays under the waypoint limit.",
    why: "DJI Fly can reject one oversized stop-and-shoot mission. Segmenting keeps automatic photo capture deterministic without forcing manual interval shooting.",
    actions: [
      { label: "Review export", action: "focus-export", primary: true },
      { label: "Use interval instead", action: "use-interval-capture" }
    ]
  },
  "interval-shooting-recommended": {
    severity: "warn",
    title: "DJI Fly interval shooting is recommended",
    detail: "Automatic waypoint photo actions are available, but interval shooting remains a compatible fallback when you do not want WPML shutter actions.",
    why: "Interval shooting captures systematic photos through DJI Fly rather than waypoint action groups.",
    actions: [
      { label: "Use interval shooting", action: "use-interval-capture", primary: true },
      { label: "Show me how", action: "wizard:interval-shooting" }
    ],
    wizard: WIZARD_INTERVAL
  },
  "manual-interval-start-required": {
    severity: "warn",
    title: "Start interval shooting before the mission",
    detail: "This KMZ flies the route only. It does not press the shutter automatically. DJI Fly interval shooting must be enabled and started manually before starting the waypoint mission.",
    why: "If interval shooting is not started, the flight can execute correctly and still save zero photos.",
    actions: [
      { label: "Mark interval plan checked", action: "ack-manual-interval", primary: true },
      { label: "Use waypoint Take Photo actions", action: "use-waypoint-capture" },
      { label: "Show tutorial", action: "wizard:interval-shooting" }
    ],
    wizard: WIZARD_INTERVAL
  },
  "unsafe-signal-loss-action": {
    severity: "warn",
    title: "Signal-loss action needs pilot review",
    detail: "Return-to-Home is recommended, but this is an operational decision the pilot must verify in DJI Fly.",
    why: "Hovering or landing on signal loss can be unsafe depending on terrain, people, battery, and landing options.",
    actions: [{ label: "Set RTH on signal loss", action: "set-rc-rth", primary: true }]
  },
  "missing-rth-altitude": {
    severity: "bad",
    title: "Set a Return-to-Home altitude",
    detail: "RTH altitude is empty. Pick a value above the highest obstacle along the route between takeoff and the mission area.",
    why: "Without an RTH altitude, the drone cannot safely climb above obstacles before returning.",
    actions: [
      { label: "Set safe altitude", action: "focus-rth", primary: true },
      { label: "Show steps", action: "wizard:rth" }
    ],
    wizard: WIZARD_RTH
  },
  "rth-altitude-too-low": {
    severity: "bad",
    title: "RTH altitude is below the safe minimum",
    detail: "Raise the Return-to-Home altitude above your minimum safe altitude.",
    why: "Returning low risks colliding with trees, buildings, or terrain.",
    actions: [{ label: "Raise RTH", action: "focus-rth", primary: true }, { label: "Show steps", action: "wizard:rth" }],
    wizard: WIZARD_RTH
  },
  "rth-altitude-over-limit": {
    severity: "bad",
    title: "RTH altitude exceeds the regulatory ceiling",
    detail: "Lower the Return-to-Home altitude below the maximum allowed altitude.",
    why: "Most jurisdictions cap drone altitude (often 120 m AGL).",
    actions: [{ label: "Lower RTH", action: "focus-rth", primary: true }]
  },
  "malformed-polygon": {
    severity: "bad",
    title: "Draw a mapping area first",
    detail: "Click on the map to add at least three corners (more is better for irregular shapes), then double-click or press Enter to finish.",
    why: "A grid mission needs a polygon to fill.",
    actions: [{ label: "Start drawing", action: "start-draw-polygon", primary: true }]
  },
  "polygon-too-small": {
    severity: "bad",
    title: "Mapping area is too small",
    detail: "Drag the corners outwards or draw a larger area. A safe mapping mission needs at least 25 m².",
    why: "Below this size the drone cannot stabilize between waypoints safely.",
    actions: [{ label: "Edit area", action: "edit-polygon", primary: true }]
  },
  "polygon-self-intersection": {
    severity: "bad",
    title: "Mapping area crosses itself",
    detail: "Drag the offending corner so the outline does not loop over itself.",
    why: "Self-intersecting polygons produce ambiguous flight paths.",
    actions: [{ label: "Edit area", action: "edit-polygon", primary: true }]
  },
  "too-few-waypoints": {
    severity: "bad",
    title: "Add more waypoints",
    detail: "Manual missions need at least two points along the path.",
    why: "A single point is a hover, not a route.",
    actions: [{ label: "Continue drawing", action: "edit-polygon", primary: true }]
  },
  "too-many-waypoints": {
    severity: "bad",
    title: "Mission has too many waypoints",
    detail: "Reduce overlap, increase altitude, or split the area into multiple flights.",
    why: "DJI Fly imposes a per-mission waypoint cap.",
    actions: [
      { label: "Lower overlap", action: "focus-overlap", primary: true },
      { label: "Raise altitude", action: "focus-altitude" }
    ]
  },
  "altitude-below-safe-minimum": {
    severity: "bad",
    title: "Some waypoints are below the safe altitude",
    detail: "Raise mission altitude above your minimum safe altitude.",
    why: "Flying low risks obstacle and terrain collisions.",
    actions: [{ label: "Raise altitude", action: "focus-altitude", primary: true }]
  },
  "altitude-over-limit": {
    severity: "bad",
    title: "Some waypoints are above the legal ceiling",
    detail: "Lower the mission altitude below the regulatory limit.",
    why: "Many jurisdictions cap drone altitude (often 120 m AGL).",
    actions: [{ label: "Lower altitude", action: "focus-altitude", primary: true }]
  },
  "illegal-speed": {
    severity: "bad",
    title: "Speed is outside the safe range",
    detail: "Adjust the speed slider into the supported range for the Mini 5 Pro.",
    why: "Speeds outside the rated envelope can fail in DJI Fly or be unsafe.",
    actions: [{ label: "Adjust speed", action: "focus-speed", primary: true }]
  },
  "unsupported-camera-action": {
    severity: "warn",
    title: "Camera triggers not yet verified for this profile",
    detail: "DJI Fly may ignore waypoint photo actions on Mini-class drones until verified on your hardware. Use safer interval shooting until tested.",
    why: "Action support varies across DJI Fly firmware versions and aircraft.",
    actions: [
      { label: "Use safer interval shooting", action: "use-interval", primary: true },
      { label: "Mark as bench-tested", action: "ack-bench" },
      { label: "Why this matters", action: "why:unsupported-camera-action" }
    ]
  },
  "duplicate-or-short-segment": {
    severity: "bad",
    title: "Waypoints are too close together",
    detail: "Drag the offending vertex to space waypoints further apart.",
    why: "Short segments prevent the drone from stabilizing between points.",
    actions: [{ label: "Edit area", action: "edit-polygon", primary: true }]
  },
  "nan-values": {
    severity: "bad",
    title: "Coordinates contain invalid values",
    detail: "Re-draw the affected geometry on the map.",
    why: "Non-finite numbers will be rejected by DJI Fly.",
    actions: [{ label: "Edit on map", action: "edit-polygon", primary: true }]
  },
  "invalid-coordinate": {
    severity: "bad",
    title: "Coordinates are out of bounds",
    detail: "Re-draw the geometry within the visible map.",
    why: "Latitudes must be -90 to 90 and longitudes -180 to 180.",
    actions: [{ label: "Edit on map", action: "edit-polygon", primary: true }]
  },
  "high-wind-risk": {
    severity: "warn",
    title: "High wind risk selected",
    detail: "Consider postponing, slowing the flight, or shrinking the area.",
    why: "Wind shortens battery life and reduces image quality.",
    actions: [{ label: "Lower wind risk", action: "wind-low" }]
  },
  "poor-battery-margin": {
    severity: "warn",
    title: "Battery margin is tight",
    detail: "Reduce the area, increase altitude, or plan a battery swap.",
    why: "Below 25% reserve there's little room for unexpected wind or detours.",
    actions: [{ label: "Raise altitude", action: "focus-altitude", primary: true }]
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
    actions: [
      { label: "Use orthomosaic-safe overlap", action: "use-safe-overlap", primary: true },
      { label: "Raise overlap manually", action: "focus-overlap" }
    ]
  },
  "airspace-not-checked": {
    severity: "warn",
    title: "Airspace and weather not confirmed",
    detail: "Check controlled airspace, geofences, NOTAMs, and weather, then confirm here.",
    why: "Geofences and weather can ground a flight that's otherwise valid.",
    actions: [{ label: "Mark airspace checked", action: "ack-airspace", primary: true }]
  },
  "terrain-uncertainty": {
    severity: "warn",
    title: "Terrain data unavailable",
    detail: "This planner is not terrain-following. Manually verify clearance using your map and local knowledge.",
    why: "Without a DEM the planner cannot adjust altitude to match the ground.",
    actions: [
      { label: "Set safe altitude", action: "focus-altitude" },
      { label: "Mark terrain checked", action: "ack-terrain", primary: true }
    ]
  },
  "battery-plan-unconfirmed": {
    severity: "warn",
    title: "Battery plan not confirmed",
    detail: "Confirm batteries are charged and the plan accounts for any required swaps.",
    why: "Most field failures trace back to battery margin.",
    actions: [{ label: "Mark battery checked", action: "ack-battery", primary: true }]
  },
  "bench-test-missing": {
    severity: "warn",
    title: "Props-off bench test not done",
    detail: "Open the imported placeholder in DJI Fly with props off to confirm the route loads.",
    why: "Catches schema mismatches before flight.",
    actions: [{ label: "Mark bench done", action: "ack-bench", primary: true }]
  },
  "pilot-acceptance-missing": {
    severity: "warn",
    title: "Pilot responsibility not acknowledged",
    detail: "Confirm that you remain the pilot in command and accept responsibility for the flight.",
    why: "This planner only assists; the pilot owns the go/no-go decision.",
    actions: [{ label: "I accept responsibility", action: "ack-responsibility", primary: true }]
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
  },
  "obstacle-avoidance-unverified": {
    severity: "warn",
    title: "Check obstacle avoidance in DJI Fly",
    detail: "Choose Bypass, Brake, or Off in DJI Fly only if supported by your Mini 5 Pro/DJI Fly environment, then mark it checked here.",
    why: "This planner may not encode every DJI Fly safety setting in KMZ, so DJI Fly remains the authority before takeoff.",
    actions: [
      { label: "Mark checked in DJI Fly", action: "ack-obstacle", primary: true },
      { label: "Show tutorial", action: "wizard:obstacle-avoidance" }
    ],
    wizard: [
      { text: "Open the generated or placeholder mission in DJI Fly before takeoff." },
      { text: "Open safety/obstacle settings and check the available modes.", detail: "Use only modes DJI Fly shows for your aircraft and firmware." },
      { text: "Select Bypass or Brake when appropriate; use Off only after a deliberate field decision." },
      { text: "Confirm visual line of sight, manual clearance, and emergency pause/RTH before starting the mission." }
    ]
  },
  "obstacle-avoidance-off": {
    severity: "warn",
    title: "Obstacle avoidance is Off",
    detail: "Off means no obstacle avoidance is planned. Use this only when the pilot deliberately accepts that condition.",
    why: "Obstacle sensing does not replace visual line of sight, and turning it off removes an automated safety layer.",
    actions: [
      { label: "Use Bypass", action: "set-obstacle-bypass", primary: true },
      { label: "Mark reviewed", action: "mark-reviewed:obstacle-avoidance-off" }
    ]
  }
};

const KNOWN_ACTIONS = new Set([
  "import-placeholder", "verify-profile", "open-profile", "set-rc-rth",
  "focus-rth", "focus-altitude", "focus-overlap", "focus-speed",
  "focus-photo-capture", "focus-export",
  "use-interval", "start-draw-polygon", "edit-polygon",
  "ack-airspace", "ack-terrain", "ack-battery", "ack-bench", "ack-responsibility", "ack-same-controller",
  "ack-obstacle", "confirm-pilot-authority", "set-obstacle-bypass", "set-obstacle-brake", "set-obstacle-off",
  "ack-manual-interval",
  "wind-low", "capture-orthomosaic", "capture-video", "capture-none", "capture-expert",
  "use-safe-overlap", "use-photo-safe-speed", "set-nadir", "use-safe-photo-interval",
  "use-interval-capture", "use-waypoint-capture", "simulate-no-camera",
  "preset-standard-orthomosaic", "preset-forest", "preset-agroforestry", "preset-corridor", "preset-oblique-3d"
]);

export function isKnownAction(action: string): boolean {
  if (KNOWN_ACTIONS.has(action)) return true;
  if (action.startsWith("wizard:")) return true;
  if (action.startsWith("why:")) return true;
  if (action.startsWith("mark-reviewed:")) return true;
  if (action.startsWith("accept-risk:")) return true;
  return false;
}

function categoryFor(issue: ValidationIssue): CategoryKey {
  if (issue.category === "ready") return "ready";
  if (issue.category === "pilot_review") return "review";
  return issue.severity === "error" ? "action" : issue.severity === "info" ? "ready" : "review";
}

function severityFor(issue: ValidationIssue, fallback: WarningSeverity): WarningSeverity {
  if (issue.category === "pilot_review") return issue.reviewed ? "good" : "warn";
  return issue.severity === "error" ? "bad" : issue.severity === "warning" ? fallback : "good";
}

function reviewActions(issue: ValidationIssue, base: WarningAction[], wizard?: WizardStep[]): WarningAction[] {
  if (issue.category !== "pilot_review" || issue.reviewed) return base;
  const id = issue.acknowledgement_id ?? issue.code;
  const actions = [...base];
  if (!actions.some((a) => a.action.startsWith("mark-reviewed:"))) {
    actions.push({ label: "Mark reviewed", action: `mark-reviewed:${id}` });
  }
  if (!actions.some((a) => a.action.startsWith("accept-risk:"))) {
    actions.push({ label: "Accept risk and continue", action: `accept-risk:${id}` });
  }
  if (wizard && !actions.some((a) => a.action.startsWith("wizard:"))) {
    actions.push({ label: "Show tutorial", action: `wizard:${id}` });
  }
  return actions;
}

export function humanize(report: ValidationReport): FriendlyWarning[] {
  const out: FriendlyWarning[] = [];
  const seen = new Set<string>();
  for (const issue of report.issues) {
    if (seen.has(issue.code)) continue;
    seen.add(issue.code);
    const tpl = TRANSLATIONS[issue.code];
    if (!tpl) {
      out.push({
        id: issue.code,
        severity: severityFor(issue, issue.severity === "warning" ? "warn" : "good"),
        category: categoryFor(issue),
        title: issue.message,
        detail: issue.solution ?? "",
        why: issue.consequence ?? "",
        actions: reviewActions(issue, [], undefined),
        reviewed: issue.reviewed,
        raw: issue
      });
    } else {
      out.push({
        id: issue.code,
        category: categoryFor(issue),
        ...tpl,
        severity: severityFor(issue, tpl.severity),
        detail: issue.reviewed ? `${tpl.detail} Reviewed by pilot.` : tpl.detail,
        actions: reviewActions(issue, tpl.actions, tpl.wizard),
        reviewed: issue.reviewed,
        raw: issue
      });
    }
  }
  return out;
}

export function categorize(warnings: FriendlyWarning[]): WarningCategory[] {
  const action: FriendlyWarning[] = [];
  const review: FriendlyWarning[] = [];
  const ready: FriendlyWarning[] = [];
  warnings.forEach((w) => {
    if (w.category === "action") action.push(w);
    else if (w.category === "review") review.push(w);
    else ready.push(w);
  });
  return [
    { key: "action", title: "Blocking errors", caption: "Must be fixed before a valid mission file can be exported", cards: action },
    { key: "review", title: "Pilot review required", caption: "Acknowledge deliberately; these remain in the export report", cards: review },
    { key: "ready", title: "Ready", caption: "Passed or reviewed", cards: ready }
  ];
}

export function readinessProgress(warnings: FriendlyWarning[]): { resolved: number; total: number } {
  const total = warnings.length;
  const resolved = warnings.filter((w) => w.category === "ready" || w.reviewed).length;
  return { resolved, total };
}

export type ReadinessState = "good" | "warn" | "bad";

export function readinessState(report: ValidationReport, exportReady: boolean): ReadinessState {
  if (exportReady) return "good";
  return report.issues.some((i) => (i.category ?? (i.severity === "error" ? "blocking" : "pilot_review")) === "blocking") ? "bad" : "warn";
}

export function readinessLabel(state: ReadinessState, exportReady: boolean): string {
  if (exportReady) return "Export available";
  if (state === "bad") return "Mission file not valid";
  return "Pilot review required";
}

export interface ChecklistItem {
  key: string;
  label: string;
  done: boolean;
}

export function exportChecklist(state: MissionState, hasArea: boolean, hasGrid: boolean, report?: ValidationReport): ChecklistItem[] {
  const unresolvedReviews = report?.issues.filter((issue) => issue.category === "pilot_review" && !issue.reviewed).length ?? 0;
  return [
    { key: "area", label: "Draw a mapping area", done: hasArea },
    { key: "grid", label: "Generate the flight path", done: hasGrid },
    { key: "folder", label: "Analyze DJI waypoint folder", done: Boolean(state.waypointReport?.compatibility?.profile_verified) },
    { key: "placeholder", label: "Identify DJI Fly placeholder KMZ", done: Boolean(state.placeholder) },
    { key: "profile", label: "Verify the Mini 5 Pro profile", done: Boolean(state.profile?.verified) },
    { key: "review", label: "Review pilot cautions", done: unresolvedReviews === 0 },
    { key: "authority", label: "Confirm pilot authority", done: state.pilotAuthorityConfirmed }
  ];
}
