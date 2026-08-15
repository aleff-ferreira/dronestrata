import "maplibre-gl/dist/maplibre-gl.css";
import "./styles.css";

import maplibregl, {
  GeoJSONSource,
  LngLatBounds,
  Map as MlMap,
  ScaleControl
} from "maplibre-gl";

import { createDefaultState, FOREST_PRESET } from "./core/defaults";
import { CAPTURE_PRESETS, recommendedCaptureMethod, recommendedPhotoIntervalSec } from "./core/capture";
import { effectiveMissionDistanceLimitM } from "./core/distancePolicy";
import type {
  Basemap,
  CompatibilityProfile,
  MissionPlan,
  MissionState,
  PilotAcknowledgement,
  PlaceholderReport,
  Point,
  UiMode,
  ValidationReport,
  WaypointDirectoryReport
} from "./core/models";
import { buildMission, missionToBackendSpec, segmentedMissionSetToBackendSpec } from "./core/mission";
import {
  acquisitionInputSignature,
  formatCheckValue,
  humanizeCheckName,
  normalizeOptimizedMission,
  withPilotReviewSettings
} from "./core/acquisitionPlan";
import { validateLocal } from "./core/validation";
import { polygonAreaM2 } from "./core/geo";
import {
  clearAcquisitionPlan,
  downloadJson,
  loadSavedAcquisitionPlan,
  loadSavedState,
  readFile,
  readFileAsDataUrl,
  saveAcquisitionPlan,
  saveState
} from "./storage";
import { styleFor } from "./mapStyle";
import {
  draftLinesGeojson,
  draftPolygonGeojson,
  capturePointGeojson,
  coverageGeojson,
  missionRouteGeojson,
  poiGeojson,
  safetyGeojson,
  waypointGeojson
} from "./geojson";
import { setSheetHeight } from "./ui/layers";
import { humanize } from "./ui/warnings";
import { debounce, geocode, parseCoordinate, type SearchResult } from "./ui/search";
import { MissionSimulator, type SimulationStatus } from "./ui/simulation";
import { DrawingEngine, type DrawingTool } from "./ui/drawing";
import { Sheet } from "./ui/sheet";
import { ctaForState, renderCta } from "./ui/cta";
import { openMenu, closeMenu, type MenuItem } from "./ui/menu";
import { Onboarding } from "./ui/onboarding";
import { WaypointAnalyzer } from "./ui/waypointAnalyzer";
import { looksLikeWindowsMtpPath, normalizeInstallRootInput } from "./installPaths";
import {
  accuracyCircleGeojson,
  accuracyLabel,
  fixFromPosition,
  isPreciseLocation,
  locationUnavailableMessage,
  shouldAutoLocate,
  STARTUP_LOCATION_OPTIONS,
  userLocationGeojson,
  zoomForAccuracy,
  type UserLocationFix
} from "./ui/location";

// ============================================================ DOM
const dronestrataIconUrl = new URL("./assets/dronestrata_icon.png", import.meta.url).href;
const root = document.querySelector<HTMLDivElement>("#app")!;
root.innerHTML = `
  <div class="appShell" role="application">
    <div id="map" aria-label="Mission map"></div>
    <div class="offlineMapGrid" id="offlineMapGrid" aria-hidden="true" hidden>
      <div class="offlineMapPanel">
        <strong>Offline planning surface</strong>
        <span>GPS, coordinates, drawings, flight lines, and mission validation stay active without internet.</span>
      </div>
    </div>

    <div class="topBar">
      <div class="brandPill" role="img" aria-label="dronestrata Flight Planner" title="dronestrata Flight Planner for Mini 5 Pro">
        <span class="brandMark" aria-hidden="true"><img src="${dronestrataIconUrl}" alt="" width="512" height="512" /></span>
        <span class="brandText"><strong>dronestrata</strong><small>Flight planner</small></span>
      </div>

      <div class="searchPanel" id="searchPanel">
        <div class="searchInputRow">
          <span class="searchIcon" aria-hidden="true">⌕</span>
          <input id="searchInput" class="searchInput" placeholder="Search a place, paste coordinates, or click the map" autocomplete="off" />
          <button id="searchClear" class="searchClear" title="Clear search" hidden>✕</button>
        </div>
        <div id="searchResults" class="searchResults" hidden></div>
      </div>

      <div class="headerCluster">
        <button id="helpChip" class="helpChip" hidden title="Reopen the getting-started panel">
          <span aria-hidden="true">?</span><span>Need help?</span>
        </button>
        <div class="modeChip" role="tablist" aria-label="Detail mode">
          <button data-mode="beginner">Beginner</button>
          <button data-mode="standard">Standard</button>
          <button data-mode="expert">Expert</button>
        </div>
        <button id="basemapBtn" class="iconBtn" title="Change basemap">🗺</button>
        <button id="themeBtn" class="iconBtn" title="Toggle dark / light">◐</button>
        <button id="moreBtn" class="iconBtn" title="More options">⋯</button>
      </div>
    </div>

    <div class="hintBubble" id="hintBubble" hidden>
      <span class="hintIcon">✎</span>
      <span id="hintText"></span>
    </div>

    <div class="emptyStatePill" id="emptyStatePill" hidden></div>

    <div class="limitedBanner" id="limitedBanner" hidden>
      <span class="dot"></span>
      <span id="limitedText">Online maps unavailable. Working in offline planning mode.</span>
    </div>

    <div class="rightRail">
      <div class="railGroup">
        <button id="zoomInBtn" title="Zoom in">＋</button>
        <button id="zoomOutBtn" title="Zoom out">−</button>
      </div>
      <div class="railGroup">
        <button id="locateBtn" title="Go to my current location" aria-label="Go to my current location">⌖</button>
        <button id="fitBtn" title="Fit to mission">⇱</button>
        <button id="northBtn" title="Reset north">N</button>
      </div>
    </div>

    <div class="northRose" id="northRose">N</div>
    <div class="coordReadout" id="coordReadout">—, —</div>
    <div class="locationStatus" id="locationStatus" hidden></div>

    <div class="toolsLauncher">
      <button id="toolsBtn" class="chipBtn" title="Mission tools">
        <span>☰</span><span>Mission tools</span>
      </button>
    </div>
    <div class="toolsDrawer" id="toolsDrawer" hidden></div>
    <input id="openProjectInput" type="file" accept=".json,.geojson,.kml" hidden />
    <input id="placeholderInput" type="file" accept=".kmz" hidden />

    <div class="primaryCtaWrap" id="primaryCtaWrap"></div>

    <div class="simBar" id="simBar" hidden>
      <button class="simBtn" id="simPlay" title="Play / pause">▶</button>
      <button class="simBtn alt" id="simReset" title="Reset">⟲</button>
      <div class="simProgress"><div id="simProgressFill"></div></div>
      <div class="simStat"><strong id="simElapsed">0:00</strong> / <span id="simTotal">0:00</span></div>
      <div class="simStat" id="simBattery">100%</div>
      <div class="simStat" id="simShots">0 / 0</div>
      <button class="simBtn alt" id="simClose" title="Close simulation">✕</button>
    </div>

    <section class="sheet" id="sheet" data-mode="collapsed" aria-label="Mission settings sheet">
      <div class="sheetHandle" id="sheetHandle" role="button" tabindex="0" aria-label="Toggle sheet"></div>
      <div class="sheetHeader">
        <span class="readinessPill" id="readinessPill"><span class="dot"></span><span id="readinessText">Not ready</span></span>
        <span class="missionTitle" id="missionTitle">New mission</span>
        <button id="undoBtn" class="iconBtn" title="Undo (Ctrl+Z)" style="width:36px;height:36px;font-size:14px;">⟲</button>
        <button id="redoBtn" class="iconBtn" title="Redo (Ctrl+Y)" style="width:36px;height:36px;font-size:14px;">⟳</button>
      </div>
      <div class="sheetBody" id="sheetBody"></div>
    </section>

    <div id="firstRun" class="firstRun" hidden role="dialog" aria-modal="true" aria-labelledby="firstRunTitle">
      <div class="panel">
        <button id="firstRunClose" class="closeBtn" aria-label="Close">✕</button>
        <h2 id="firstRunTitle">Plan your first mission</h2>
        <p>Search for a place, then choose how to draw the area. You can change anything later.</p>
        <div class="choices">
          <button class="choiceCard" data-choice="polygon">
            <span class="choiceIcon">▱</span>
            <span>
              <span class="title">Map a field or forest patch</span>
              <span class="desc">Best for surveys, agroforestry, canopy mapping</span>
            </span>
          </button>
          <button class="choiceCard" data-choice="line">
            <span class="choiceIcon">↘</span>
            <span>
              <span class="title">Fly along a line</span>
              <span class="desc">Roads, rivers, trails, fences</span>
            </span>
          </button>
          <button class="choiceCard" data-choice="poi">
            <span class="choiceIcon">◎</span>
            <span>
              <span class="title">Circle a point of interest</span>
              <span class="desc">Tree, structure, observation orbit</span>
            </span>
          </button>
        </div>
        <button id="firstRunSkip" class="skip">I'll explore on my own</button>
      </div>
    </div>

    <div id="toast" class="toast"></div>
  </div>
`;

// ============================================================ STATE

let state: MissionState = loadSavedState();
let optimizedMission: MissionPlan | null = null;
let acquisitionManifest: Record<string, any> | null = null;
let acquisitionSourceSignature: string | null = null;
const storedAcquisitionPlan = loadSavedAcquisitionPlan();
if (storedAcquisitionPlan.status === "plan" && storedAcquisitionPlan.plan.signature === acquisitionInputSignature(state)) {
  optimizedMission = storedAcquisitionPlan.plan.optimizedMission;
  acquisitionManifest = storedAcquisitionPlan.plan.acquisitionManifest;
  acquisitionSourceSignature = storedAcquisitionPlan.plan.signature;
  showToast("Restored optimized acquisition plan.");
} else if (storedAcquisitionPlan.status !== "none") {
  clearAcquisitionPlan();
  showToast(storedAcquisitionPlan.status === "plan"
    ? "Saved optimized acquisition plan discarded: mission inputs changed since it was computed. Re-optimize to restore."
    : "Saved optimized acquisition plan discarded: the stored record was unreadable.");
}
let mission: MissionPlan;
let validation: ValidationReport;
try {
  mission = activeMission();
  validation = validateLocal(mission, state);
} catch (error) {
  // A restored plan that the decoder accepted but validation cannot walk
  // must not boot-loop the planner: discard it (fail closed) and fall back to
  // the locally generated mission instead of crashing at module load.
  if (!optimizedMission) throw error;
  optimizedMission = null;
  acquisitionManifest = null;
  acquisitionSourceSignature = null;
  clearAcquisitionPlan();
  showToast("Saved optimized acquisition plan discarded: the stored record could not be validated.");
  mission = activeMission();
  validation = validateLocal(mission, state);
}
const undoStack: MissionState[] = [];
const redoStack: MissionState[] = [];
let simulator: MissionSimulator | null = null;
let mapErrorCount = 0;
let userLocation: UserLocationFix | null = null;
let locationWatchId: number | null = null;
let followUserLocation = false;
let locationRequestInFlight = false;
let plannerActive = true;
let plannerViewportReady = false;

const LOCATION_OPTIONS: PositionOptions = {
  enableHighAccuracy: true,
  timeout: 20000,
  maximumAge: 0
};

// ============================================================ MAP

const mapEl = document.querySelector<HTMLDivElement>("#map")!;
const map: MlMap = new maplibregl.Map({
  container: mapEl,
  style: styleFor(state.basemap),
  center: [0, 20],
  zoom: 2,
  attributionControl: { compact: true },
  pitchWithRotate: false,
  dragRotate: false,
  doubleClickZoom: false
});
map.addControl(new ScaleControl({ maxWidth: 140, unit: "metric" }), "bottom-left");

map.on("load", () => {
  plannerViewportReady = true;
  map.resize();
  installLayers();
  refreshAll();
  applyPlannerViewport();
});
map.on("style.load", () => { installLayers(); refreshAll(); });
map.on("error", () => {
  mapErrorCount += 1;
  if (mapErrorCount > 4) {
    activateOfflineMap("Online basemap tiles are failing. Offline planning mode is active; mission geometry and GPS still work.");
  }
});
map.on("rotate", () => {
  document.getElementById("northRose")!.style.transform = `rotate(${-map.getBearing()}deg)`;
});
map.on("mousemove", (e) => {
  document.getElementById("coordReadout")!.textContent = `${e.lngLat.lat.toFixed(5)}, ${e.lngLat.lng.toFixed(5)}`;
});
map.on("dragstart", () => {
  followUserLocation = false;
});
map.getCanvas().addEventListener("pointerdown", () => {
  followUserLocation = false;
}, { passive: true });

map.on("click", (e) => {
  const point: Point = { lat: e.lngLat.lat, lon: e.lngLat.lng, alt_m: state.settings.altitude_m };
  if (drawing.handleMapClick(point, e.originalEvent as MouseEvent)) return;
  // clicking empty map dismisses the selected vertex
  drawing.clearSelection();
});
map.on("dblclick", (e) => {
  if (drawing.handleMapDoubleClick()) e.preventDefault();
});

function installLayers(): void {
  if (!map.isStyleLoaded()) return;
  ["draftPolygon", "draftLines", "coverage", "missionRoute", "capturePoints", "waypoints", "poi", "safety", "userAccuracy", "userLocation"].forEach((id) => {
    if (!map.getSource(id)) map.addSource(id, { type: "geojson", data: { type: "FeatureCollection", features: [] } });
  });
  if (!map.getLayer("draftPolygonFill")) {
    map.addLayer({ id: "userAccuracyFill", type: "fill", source: "userAccuracy",
      paint: { "fill-color": "#f92f8b", "fill-opacity": 0.14 } });
    map.addLayer({ id: "userAccuracyOutline", type: "line", source: "userAccuracy",
      paint: { "line-color": "#f92f8b", "line-width": 1.6, "line-opacity": 0.7 } });
    map.addLayer({ id: "userLocationHalo", type: "circle", source: "userLocation",
      paint: { "circle-radius": 15, "circle-color": "#f92f8b", "circle-opacity": 0.18 } });
    map.addLayer({ id: "userLocationDot", type: "circle", source: "userLocation",
      paint: {
        "circle-radius": 6,
        "circle-color": "#f92f8b",
        "circle-stroke-color": "#ffffff",
        "circle-stroke-width": 2.5
      } });
    map.addLayer({ id: "draftPolygonFill", type: "fill", source: "draftPolygon",
      paint: { "fill-color": "#18ddf3", "fill-opacity": 0.18 } });
    map.addLayer({ id: "draftPolygonOutline", type: "line", source: "draftPolygon",
      paint: { "line-color": "#18ddf3", "line-width": 2.4 } });
    map.addLayer({ id: "draftPolygonInvalid", type: "line", source: "draftPolygon",
      filter: ["==", ["get", "invalid"], true],
      paint: { "line-color": "#ff6b6b", "line-width": 3, "line-dasharray": [2, 2] } });
    map.addLayer({ id: "draftLines", type: "line", source: "draftLines",
      paint: { "line-color": "#fbbf24", "line-width": 2.2, "line-dasharray": [2, 2] } });
    map.addLayer({ id: "coverageFill", type: "fill", source: "coverage",
      paint: {
        "fill-color": ["match", ["get", "status"], "good", "#18a058", "warn", "#fbbf24", "#ff6b6b"],
        "fill-opacity": 0.11
      } });
    map.addLayer({ id: "coverageOutline", type: "line", source: "coverage",
      paint: {
        "line-color": ["match", ["get", "status"], "good", "#18a058", "warn", "#fbbf24", "#ff6b6b"],
        "line-width": 1,
        "line-opacity": 0.55
      } });
    map.addLayer({ id: "missionRoute", type: "line", source: "missionRoute",
      paint: { "line-color": ["coalesce", ["get", "color"], "#38b56a"], "line-width": 3.2, "line-opacity": 0.95 } });
    map.addLayer({
      id: "missionRouteArrow", type: "symbol", source: "missionRoute",
      layout: { "symbol-placement": "line", "text-field": "▶", "text-size": 14, "symbol-spacing": 90, "text-keep-upright": false },
      paint: { "text-color": "#ffffff", "text-halo-color": "#000000", "text-halo-width": 1.2 }
    });
    map.addLayer({ id: "waypointsCircle", type: "circle", source: "waypoints",
      paint: {
        "circle-radius": 4,
        "circle-color": ["match", ["get", "status"], "error", "#ff6b6b", "warning", "#fbbf24", "#ffffff"],
        "circle-stroke-color": "#0f1620",
        "circle-stroke-width": 1.5
      } });
    map.addLayer({ id: "capturePointsCircle", type: "circle", source: "capturePoints",
      paint: {
        "circle-radius": 3,
        "circle-color": ["match", ["get", "status"], "good", "#18a058", "warn", "#fbbf24", "#ff6b6b"],
        "circle-stroke-color": "#ffffff",
        "circle-stroke-width": 1
      } });
    map.addLayer({ id: "poiCircle", type: "circle", source: "poi",
      filter: ["==", ["geometry-type"], "Point"],
      paint: { "circle-radius": 8, "circle-color": "#f92f8b", "circle-stroke-color": "#ffffff", "circle-stroke-width": 2 } });
    map.addLayer({ id: "orbitPreview", type: "line", source: "poi",
      filter: ["==", ["geometry-type"], "LineString"],
      paint: { "line-color": "#f92f8b", "line-width": 2, "line-dasharray": [2, 2] } });
    map.addLayer({ id: "safetyLine", type: "line", source: "safety",
      paint: { "line-color": "#fbbf24", "line-width": 1.5, "line-dasharray": [1, 2], "line-opacity": 0.6 } });
  }
  refreshUserLocationLayer();
}

function setSourceData(id: string, data: GeoJSON.FeatureCollection): void {
  const src = map.getSource(id) as GeoJSONSource | undefined;
  if (src) src.setData(data);
}

function refreshMapData(): void {
  if (!map.isStyleLoaded()) return;
  setSourceData("draftPolygon", draftPolygonGeojson(state));
  setSourceData("draftLines", draftLinesGeojson(state));
  setSourceData("coverage", state.gridGenerated ? coverageGeojson(state, mission) : { type: "FeatureCollection", features: [] });
  setSourceData("missionRoute", state.gridGenerated ? missionRouteGeojson(mission) : { type: "FeatureCollection", features: [] });
  setSourceData("capturePoints", state.gridGenerated ? capturePointGeojson(state, mission) : { type: "FeatureCollection", features: [] });
  setSourceData("waypoints", state.gridGenerated ? waypointGeojson(mission, validation) : { type: "FeatureCollection", features: [] });
  setSourceData("poi", poiGeojson(state));
  setSourceData("safety", state.gridGenerated ? safetyGeojson(state, mission) : { type: "FeatureCollection", features: [] });
  refreshUserLocationLayer();
  drawing.rebuildMarkers(mission);
}

function refreshUserLocationLayer(): void {
  if (!map.isStyleLoaded()) return;
  setSourceData("userLocation", userLocationGeojson(userLocation));
  setSourceData("userAccuracy", accuracyCircleGeojson(userLocation));
}

// ============================================================ DRAWING / SHEET / ONBOARDING

const drawing = new DrawingEngine({
  map,
  host: {
    state,
    pushUndo,
    recompute,
    recomputeLight,
    finishGeometry: () => { recompute(); fitMission(); showToast("Flight path generated. Drag a corner or the rotation handle to refine."); },
    fitMission
  }
});

const sheet = new Sheet({
  state,
  mission: () => mission,
  validation: () => validation,
  exportReady: () => exportReady(),
  hasGeometry: () => hasGeometry(),
  hasGrid: () => state.gridGenerated,
  setSetting: (key, value) => {
    pushUndo();
    (state.settings as any)[key] = value;
    if (
      state.settings.capture_mode === "orthomosaic"
      && state.settings.capture_method === "interval"
      && ["altitude_m", "speed_mps", "frontal_overlap", "side_overlap"].includes(key)
    ) {
      recomputePhotoInterval();
    }
    recompute();
  },
  resolveAction,
  importPlaceholder: () => document.getElementById("placeholderInput")!.click(),
  exportKmz: () => void exportKmz(),
  exportCapabilityProbe: () => void exportCapabilityProbe(),
  browseInstallRoot: () => void openInstallRootBrowser(),
  scanDjiFlyInstall: () => void scanDjiFlyInstall(),
  dryRunDjiFlyInstall: () => void dryRunDjiFlyInstall(),
  applyDjiFlyInstall: () => void applyDjiFlyInstall(),
  setInstallRoot: (path) => {
    const normalized = normalizeInstallRootInput(path);
    pushUndo();
    state.installTool.waypointRoot = normalized.trim();
    state.installTool.dryRunReport = null;
    state.installTool.lastInstallReport = null;
    recompute();
    if (looksLikeWindowsMtpPath(path)) showMtpPathGuidance(path);
    else if (normalized !== path.trim()) showToast("Converted Windows drive path to its WSL /mnt path.");
  },
  setInstallPlaceholder: (selector) => {
    pushUndo();
    state.installTool.selectedPlaceholder = selector;
    state.installTool.dryRunReport = null;
    state.installTool.lastInstallReport = null;
    recompute();
  },
  simulate: openSimulation,
  optimizeAcquisition: () => openAcquisitionOptimizer(),
  acquisitionSummary: () => acquisitionManifest ? {
    level_count: acquisitionManifest.levels?.length ?? 0,
    photograph_count: acquisitionManifest.estimate?.photograph_count ?? 0,
    target_product_tier: acquisitionManifest.target_product_tier,
    oblique_tie_count: acquisitionManifest.selected_design?.oblique_tie_count ?? 0,
    flight_distance_m: acquisitionManifest.estimate?.flight_distance_m ?? 0
  } : null,
  downloadAcquisitionManifest: () => {
    if (acquisitionManifest) downloadJson(`${state.settings.name}.acquisition-manifest.json`, acquisitionManifest);
  },
  discardAcquisitionPlan: () => {
    // Operator escape named by the server's manifest refusals: fly the
    // locally generated route without an acquisition claim. The flight
    // parameters the plan applied stay as the operator sees them.
    if (!optimizedMission && !acquisitionManifest) return;
    pushUndo();
    optimizedMission = null;
    acquisitionManifest = null;
    acquisitionSourceSignature = null;
    clearAcquisitionPlan();
    recompute();
    showToast("Optimized acquisition plan discarded. The locally generated route is active; exports carry no acquisition manifest or evidence claim.");
  },
  applyAltitude: applyAltitudeToGeometry,
  saveState: () => saveState(state)
});

const onboarding = new Onboarding(state, {
  startPolygon: () => drawing.startTool("polygon"),
  startLine: () => drawing.startTool("line"),
  startPoi: () => drawing.startTool("poi"),
  focusSearch: () => document.getElementById("searchInput")!.focus(),
  saveState: () => saveState(state)
});

function adoptWaypointEvidence(
  report: WaypointDirectoryReport,
  profile: CompatibilityProfile | null,
  placeholder: PlaceholderReport | null
): void {
  state.waypointReport = report;
  if (profile) state.profile = profile;
  if (placeholder) {
    state.placeholder = placeholder;
    state.preflight.placeholder = true;
    state.preflight.sameController = true;
  }
  if (profile?.camera) state.camera = { ...state.camera, ...profile.camera };
  if (profile) {
    state.settings.speed_mps = clampNumber(state.settings.speed_mps, profile.min_speed_mps, profile.max_speed_mps);
    if (profile.action_support?.takePhoto && state.settings.capture_mode === "orthomosaic") {
      state.settings.capture_method = "waypoint";
      state.settings.trigger_mode = "waypoint";
      state.settings.manual_interval_required = false;
    } else if (!profile.action_support?.takePhoto) {
      state.settings.capture_method = "interval";
      state.settings.trigger_mode = "interval";
      state.settings.manual_interval_required = true;
    }
  }
  const limits = report.derived_limits ?? {};
  if (Number.isFinite(Number(limits.gimbal_pitch_min_deg)) && Number.isFinite(Number(limits.gimbal_pitch_max_deg))) {
    state.settings.gimbal_pitch_deg = clampNumber(
      state.settings.gimbal_pitch_deg,
      Number(limits.gimbal_pitch_min_deg),
      Number(limits.gimbal_pitch_max_deg)
    );
  }
  if (Array.isArray(limits.obstacle_avoidance_options) && limits.obstacle_avoidance_options.length) {
    state.settings.obstacle_avoidance_source = "confirmed from imported DJI Fly capability files";
  } else {
    state.settings.obstacle_avoidance_source = "not found in imported DJI Fly capability files; user must verify in DJI Fly";
    state.settings.obstacle_avoidance_encoded = false;
    state.settings.obstacle_avoidance_confirmed = false;
  }
  if (state.settings.capture_mode === "orthomosaic") recomputePhotoInterval();
}

const waypointAnalyzer = new WaypointAnalyzer({
  onAnalyzed: (report, profile, placeholder) => {
    pushUndo();
    adoptWaypointEvidence(report, profile, placeholder);
    recompute();
    showToast(profile ? "Mini 5 Pro profile verified from waypoint folder." : "Waypoint folder analyzed.");
  }
});

// ============================================================ STATE OPS

function invalidateInstallPreview(): void {
  state.installTool.dryRunReport = null;
}

function pushUndo(): void {
  invalidateInstallPreview();
  undoStack.push(JSON.parse(JSON.stringify(state)) as MissionState);
  if (undoStack.length > 50) undoStack.shift();
  redoStack.length = 0;
}

function undo(): void {
  const prev = undoStack.pop();
  if (!prev) return;
  redoStack.push(JSON.parse(JSON.stringify(state)) as MissionState);
  Object.assign(state, prev);
  invalidateInstallPreview();
  recompute();
}

function redo(): void {
  const next = redoStack.pop();
  if (!next) return;
  undoStack.push(JSON.parse(JSON.stringify(state)) as MissionState);
  Object.assign(state, next);
  invalidateInstallPreview();
  recompute();
}

function recomputeLight(): void {
  mission = activeMission();
  validation = validateLocal(mission, state);
  refreshMapData();
  refreshCta();
  refreshHint();
}

function recompute(): void {
  mission = activeMission();
  validation = validateLocal(mission, state);
  saveState(state);
  refreshAll();
}

function activeMission(): MissionPlan {
  if (optimizedMission && acquisitionSourceSignature === acquisitionInputSignature(state)) {
    // Pilot-review settings (obstacle avoidance acknowledgement, RTH, wind
    // risk, ...) are not bound by the signature, so they are read live
    // instead of from the applied snapshot.
    return withPilotReviewSettings(optimizedMission, state.settings);
  }
  if (optimizedMission || acquisitionManifest) {
    optimizedMission = null;
    acquisitionManifest = null;
    acquisitionSourceSignature = null;
    clearAcquisitionPlan();
    showToast("Optimized acquisition plan cleared — inputs changed. Re-optimize to restore.");
  }
  return buildMission(state, state.gridGenerated);
}

function refreshAll(): void {
  refreshMapData();
  sheet.render();
  refreshCta();
  refreshHint();
  refreshMode();
  onboarding.refresh(hasGeometry(), Boolean(state.drawing.kind));
  document.body.dataset.theme = state.theme;
}

function applyAltitudeToGeometry(): void {
  const a = state.settings.altitude_m;
  state.polygon = state.polygon.map((p) => ({ ...p, alt_m: a }));
  state.centerline = state.centerline.map((p) => ({ ...p, alt_m: a }));
  state.manualPoints = state.manualPoints.map((p) => ({ ...p, alt_m: a }));
  if (state.poi) state.poi = { ...state.poi, alt_m: a };
  recompute();
}

function openAcquisitionOptimizer(): void {
  if (state.polygon.length < 3) {
    showToast("Draw an AOI polygon before optimizing acquisition geometry.");
    return;
  }
  document.getElementById("acquisitionOptimizerOverlay")?.remove();
  const currentGsd = mission.stats?.gsd_cm_px ?? 2.5;
  const profileMax = state.profile?.max_regulatory_altitude_m ?? state.settings.max_regulatory_altitude_m;
  const effectiveMax = Math.min(250, profileMax);
  const overlay = document.createElement("div");
  overlay.id = "acquisitionOptimizerOverlay";
  overlay.className = "modalOverlay";
  overlay.innerHTML = `
    <div class="modalCard acquisitionOptimizerModal" role="dialog" aria-modal="true" aria-labelledby="acquisitionOptimizerTitle">
      <div class="modalHeader">
        <div>
          <h2 id="acquisitionOptimizerTitle" class="modalTitle">Optimize evidence-driven acquisition</h2>
          <p class="modalSubtitle">Searches camera networks from footprint, GSD, relief, matchability, ray diversity, boundary support, route cost, and target product claim. It does not assume 1+4+16 or fixed 60% overlap.</p>
        </div>
        <button class="modalClose" id="acquisitionOptimizerClose" aria-label="Close">x</button>
      </div>
      <div class="modalBody">
        <div class="acquisitionFormGrid">
          <label><span>Target product</span><select id="acquisitionTier">
            <option value="survey">Survey</option>
            <option value="reconnaissance">Reconnaissance</option>
            <option value="qualified_fallback">Qualified fallback</option>
          </select></label>
          <label><span>Target GSD (cm/pixel)</span><input id="acquisitionGsd" type="number" min="0.1" max="100" step="0.1" value="${Number(currentGsd).toFixed(2)}" /></label>
          <label><span>Operational maximum altitude (m)</span><input id="acquisitionMaxAltitude" type="number" min="5" max="${effectiveMax}" step="1" value="${effectiveMax}" /></label>
          <label><span>Minimum altitude (m)</span><input id="acquisitionMinAltitude" type="number" min="1" max="${effectiveMax}" step="1" value="${state.profile?.min_altitude_m ?? 20}" /></label>
          <label><span>Terrain relief (m)</span><input id="acquisitionTerrainRelief" type="number" min="0" max="500" step="1" value="0" /></label>
          <label><span>Canopy/object relief (m)</span><input id="acquisitionCanopyRelief" type="number" min="0" max="250" step="1" value="20" /></label>
          <label><span>Expected matchability</span><select id="acquisitionMatchability">
            <option value="good">Good / distinctive</option>
            <option value="medium" selected>Medium</option>
            <option value="poor">Poor / repetitive canopy</option>
          </select></label>
          <label><span>Altitude reference</span><select id="acquisitionAltitudeReference">
            <option value="above_takeoff">Above takeoff (relief-conservative)</option>
          </select></label>
          <label><span>Minimum clearance over highest relief (m)</span><input id="acquisitionClearance" type="number" min="2" max="200" step="1" value="15" /></label>
          <label class="acquisitionCheckbox"><input id="acquisitionObliques" type="checkbox" checked /><span>Allow optimizer-selected oblique ties</span></label>
        </div>
        <div class="tinyHint strongHint">Generated flight altitudes are capped at ${effectiveMax.toFixed(0)} m here: the lower profile/operational limit wins, and 250 m is absolute. Relief inputs conservatively raise the above-takeoff clearance floor; they are not a terrain model. DSM-backed terrain following is not emitted by this exporter.</div>
        <div id="acquisitionOptimizerResult" class="reportPlain compact"></div>
        <div class="modalActions">
          <button class="chipBtn" id="acquisitionOptimizerCancel">Cancel</button>
          <button class="primaryCta compact" id="acquisitionOptimizerRun">Simulate and optimize</button>
          <button class="primaryCta compact success" id="acquisitionOptimizerApply" hidden>Apply optimized route</button>
        </div>
      </div>
    </div>
  `;
  document.body.appendChild(overlay);
  const close = () => overlay.remove();
  overlay.addEventListener("click", (event) => { if (event.target === overlay) close(); });
  document.getElementById("acquisitionOptimizerClose")?.addEventListener("click", close);
  document.getElementById("acquisitionOptimizerCancel")?.addEventListener("click", close);
  let pending: { manifest: Record<string, any>; mission: any } | null = null;
  const applyButton = () => document.getElementById("acquisitionOptimizerApply") as HTMLButtonElement | null;
  document.getElementById("acquisitionOptimizerRun")?.addEventListener("click", async () => {
    const button = document.getElementById("acquisitionOptimizerRun") as HTMLButtonElement;
    const resultBox = document.getElementById("acquisitionOptimizerResult")!;
    const value = (id: string) => Number((document.getElementById(id) as HTMLInputElement).value);
    // A previous search's plan must not stay applicable while a new search
    // runs or after it fails: only the plan shown in the result box is
    // ever the one Apply installs.
    pending = null;
    const apply = applyButton();
    if (apply) apply.hidden = true;
    button.disabled = true;
    button.textContent = "Searching camera networks…";
    resultBox.innerHTML = "<p>Evaluating connected view graphs, per-cell rays, GSD support, boundary coverage, and flight cost.</p>";
    try {
      const response = await fetch("/api/acquisition/optimize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: state.settings.name,
          polygon: state.polygon,
          camera: state.profile?.camera ?? state.camera,
          target_product_tier: (document.getElementById("acquisitionTier") as HTMLSelectElement).value,
          target_gsd_cm_px: value("acquisitionGsd"),
          operational_min_altitude_m: value("acquisitionMinAltitude"),
          operational_max_altitude_m: value("acquisitionMaxAltitude"),
          terrain_relief_m: value("acquisitionTerrainRelief"),
          canopy_relief_m: value("acquisitionCanopyRelief"),
          minimum_clearance_m: value("acquisitionClearance"),
          expected_matchability: (document.getElementById("acquisitionMatchability") as HTMLSelectElement).value,
          altitude_reference: (document.getElementById("acquisitionAltitudeReference") as HTMLSelectElement).value,
          allow_oblique_views: (document.getElementById("acquisitionObliques") as HTMLInputElement).checked,
          speed_mps: state.settings.speed_mps,
          capture_dwell_s: state.settings.hover_before_photo_sec,
          capture_method: "waypoint",
          preferred_heading_deg: state.settings.grid_angle_deg,
          max_mission_distance_m: effectiveMissionDistanceLimitM(state.profile)
        })
      });
      const result = await response.json().catch(() => ({} as any));
      if (response.status === 401 || response.status === 403) {
        // Authentication problem, not a geometric result: say so explicitly
        // instead of reporting "No exportable plan".
        resultBox.innerHTML = `<p><strong>Server authorization required.</strong> ${esc(String(result.error ?? "Pair this browser with the DroneStrata server."))} Open the paired DroneStrata URL in this browser, then run the optimization again. No camera-network search was performed.</p>`;
        pending = null;
        return;
      }
      if (!response.ok || !result.ok) {
        const reasons = result.manifest?.reasons ?? [result.error ?? "No feasible camera network was found."];
        const failed = result.manifest?.closest_attempts?.[0]?.checks?.filter((check: any) => !check.passed) ?? [];
        resultBox.innerHTML = `<p><strong>No exportable plan.</strong> ${reasons.map((reason: string) => esc(reason)).join(" ")}</p>${failed.length ? `<ul>${failed.map((check: any) => `<li>${esc(humanizeCheckName(String(check.name)))}: ${formatCheckValue(check.observed)} observed; ${formatCheckValue(check.required)} required</li>`).join("")}</ul>` : ""}${result.manifest ? `<div class="modalActions"><button class="chipBtn" id="acquisitionInfeasibilityDownload">Download infeasibility record</button></div>` : ""}`;
        if (result.manifest) {
          document.getElementById("acquisitionInfeasibilityDownload")?.addEventListener("click", () => {
            downloadJson(`${state.settings.name}.acquisition-infeasibility.json`, result.manifest);
          });
        }
        pending = null;
        return;
      }
      pending = result;
      const manifest = result.manifest;
      const coverage = manifest.acquisition_geometry_qa?.coverage ?? {};
      const levels = Array.isArray(manifest.levels) ? manifest.levels : [];
      const batterySegments = Number(manifest.estimate.battery_segments);
      resultBox.innerHTML = `
        <p><strong>${Number(manifest.estimate.photograph_count)} photos across ${levels.length} level${levels.length === 1 ? "" : "s"}.</strong> ${Number(manifest.estimate.flight_distance_m).toFixed(0)} m, ${Number(manifest.estimate.flight_time_min).toFixed(1)} min, ${batterySegments} battery segment${batterySegments === 1 ? "" : "s"}.</p>
        <ul>${levels.map((level: any) => `<li>${esc(String(level.level_id))} ${esc(String(level.role ?? ""))}: ${Number(level.altitude_m).toFixed(0)} m, ${Math.round(100 * Number(level.forward_overlap))}%/${Math.round(100 * Number(level.side_overlap))}% forward/side overlap, heading ${Number(level.heading_deg).toFixed(0)}°, ${Number(level.planned_image_count)} photos</li>`).join("")}</ul>
        <p>Fine measured geometry proxy ${(100 * Number(coverage.fine_geometry_authoritative_fraction ?? 0)).toFixed(1)}%; boundary two-view support ${(100 * Number(coverage.boundary_two_view_fraction ?? 0)).toFixed(1)}%; ${Number(manifest.parent_child_graph.global_view_graph.edge_count)} bounded match pairs.</p>
        <p>${esc(String(manifest.decisions?.[0] ?? "Constraints passed."))}</p>
      `;
      const readyApply = applyButton();
      if (readyApply) readyApply.hidden = false;
    } catch (error) {
      resultBox.textContent = `Optimization failed: ${(error as Error).message}`;
      pending = null;
    } finally {
      button.disabled = false;
      button.textContent = "Simulate and optimize";
    }
  });
  document.getElementById("acquisitionOptimizerApply")?.addEventListener("click", () => {
    if (!pending) return;
    pushUndo();
    acquisitionManifest = pending.manifest;
    const settings = pending.mission?.settings ?? {};
    state.settings.altitude_m = Number(settings.altitude_m ?? state.settings.altitude_m);
    state.settings.frontal_overlap = Number(settings.frontal_overlap ?? state.settings.frontal_overlap);
    state.settings.side_overlap = Number(settings.side_overlap ?? state.settings.side_overlap);
    state.settings.grid_angle_deg = Number(settings.grid_angle_deg ?? state.settings.grid_angle_deg);
    state.settings.photo_spacing_m = Number(pending.mission?.stats?.trigger_spacing_m ?? state.settings.photo_spacing_m);
    state.settings.photo_action_strategy = String(settings.photo_action_strategy ?? state.settings.photo_action_strategy);
    state.settings.capture_method = "waypoint";
    state.settings.trigger_mode = "waypoint";
    state.settings.manual_interval_required = false;
    // The plan's RTH recommendation (its highest level, capped at the
    // ceiling) becomes the operator-visible setting; RTH is pilot-review
    // afterwards and no longer frozen in the applied snapshot.
    if (typeof settings.rth_height_m === "number" && Number.isFinite(settings.rth_height_m) && settings.rth_height_m > 0) {
      state.settings.rth_height_m = settings.rth_height_m;
    }
    state.gridGenerated = true;
    const appliedMission = normalizeOptimizedMission(pending.mission, state, pending.manifest);
    const appliedSignature = acquisitionInputSignature(state);
    optimizedMission = appliedMission;
    acquisitionSourceSignature = appliedSignature;
    mission = withPilotReviewSettings(appliedMission, state.settings);
    validation = validateLocal(mission, state);
    saveState(state);
    saveAcquisitionPlan({
      optimizedMission: appliedMission,
      acquisitionManifest: pending.manifest,
      signature: appliedSignature
    });
    refreshAll();
    fitMission();
    close();
    showToast(`Applied ${pending.manifest.estimate.photograph_count} evidence-optimized capture observations.`);
  });
}

// ============================================================ CTA / HINT

function hasGeometry(): boolean {
  if (state.missionType === "poi_orbit") return Boolean(state.poi);
  if (state.missionType === "corridor") return state.centerline.length >= 2;
  if (state.missionType === "manual" || state.missionType === "repeatable_monitoring") return state.manualPoints.length >= 2;
  return state.polygon.length >= 3;
}

function exportReady(): boolean {
  const hasBlockingIssue = validation.issues.some((issue) =>
    (issue.category ?? (issue.severity === "error" ? "blocking" : "pilot_review")) === "blocking"
  );
  return mission.waypoints.length > 0 && !hasBlockingIssue;
}

// Mirrors STRUCTURAL_EXPORT_CODES in mission_planner/validation.py: checks that
// make a coherent KMZ impossible. Every other blocking check is a strong
// recommendation the operator may override with a recorded reason.
const STRUCTURAL_EXPORT_CODES = new Set([
  "no-waypoints",
  "nan-coordinate",
  "coordinate-bounds",
  "unsupported-height-mode",
  "enum-invalid",
  "payload-position-invalid",
  "hover-before-photo-negative",
  // Client-side analogs from core/validation.ts.
  "nan-values",
  "invalid-coordinate",
  "too-few-waypoints",
  "polygon-too-small",
  "polygon-self-intersection"
]);

function blockingIssues() {
  return validation.issues.filter((issue) =>
    (issue.category ?? (issue.severity === "error" ? "blocking" : "pilot_review")) === "blocking"
  );
}

function structuralBlockers() {
  return blockingIssues().filter((issue) => STRUCTURAL_EXPORT_CODES.has(issue.code) || issue.code.startsWith("mission-set-"));
}

function overridableBlockers() {
  return blockingIssues().filter((issue) => !STRUCTURAL_EXPORT_CODES.has(issue.code) && !issue.code.startsWith("mission-set-"));
}

function confirmOperatorOverride(
  actionLabel: string,
  issueList?: Array<{ code?: string; message: string; consequence?: string | null }>
): Promise<string | null> {
  const esc = (s: string): string =>
    s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" }[c]!));
  const issues = issueList ?? overridableBlockers();
  return new Promise((resolve) => {
    const overlay = document.createElement("div");
    overlay.className = "modalOverlay";
    overlay.innerHTML = `
      <div class="modalCard" role="dialog" aria-modal="true" aria-labelledby="overrideTitle">
        <div class="modalHeader">
          <div>
            <h2 id="overrideTitle" class="modalTitle">Blocking checks: proceed with a recorded override?</h2>
            <p class="modalSubtitle">DroneStrata strongly recommends resolving these before you ${esc(actionLabel)}. You stay in command: you can proceed anyway, and your decision is recorded with the mission.</p>
          </div>
          <button class="modalClose" id="overrideCancelX" aria-label="Close">x</button>
        </div>
        <div class="modalBody">
          <ul class="wizardCauses">
            ${issues.map((issue) => `<li>${issue.code ? `<strong>${esc(issue.code)}</strong>: ` : ""}${esc(issue.message)}${issue.consequence ? `<br><em>${esc(issue.consequence)}</em>` : ""}</li>`).join("")}
          </ul>
          <label for="overrideReason"><strong>Why are you proceeding?</strong> (required, saved in the export audit)</label>
          <textarea id="overrideReason" class="tutorialSearch" rows="3" style="width:100%;margin-top:6px;" placeholder="Example: survey site is private land with clearance; accepted longer mission"></textarea>
          <div class="modalActions">
            <button class="chipBtn" id="overrideCancel">Go back and resolve</button>
            <button class="primaryCta compact danger" id="overrideConfirm">Proceed with recorded override</button>
          </div>
        </div>
      </div>
    `;
    const close = (value: string | null): void => {
      overlay.remove();
      resolve(value);
    };
    overlay.addEventListener("click", (e) => { if (e.target === overlay) close(null); });
    overlay.querySelector<HTMLButtonElement>("#overrideCancelX")?.addEventListener("click", () => close(null));
    overlay.querySelector<HTMLButtonElement>("#overrideCancel")?.addEventListener("click", () => close(null));
    overlay.querySelector<HTMLButtonElement>("#overrideConfirm")?.addEventListener("click", () => {
      const reason = overlay.querySelector<HTMLTextAreaElement>("#overrideReason")?.value.trim() ?? "";
      if (!reason) {
        showToast("Enter a short reason; it is recorded with the overridden export.");
        return;
      }
      close(reason);
    });
    document.body.appendChild(overlay);
    overlay.querySelector<HTMLTextAreaElement>("#overrideReason")?.focus();
  });
}

function refreshCta(): void {
  const wrap = document.getElementById("primaryCtaWrap")!;
  const spec = ctaForState({
    state,
    hasGeometry: hasGeometry(),
    exportReady: exportReady(),
    exportOverridable: mission.waypoints.length > 0 && !structuralBlockers().length && overridableBlockers().length > 0,
    finishGeometry: () => drawing.finish(),
    cancelDrawing: () => drawing.cancel(),
    popLastVertex: () => drawing.popLastVertex(),
    startPolygon: () => drawing.startTool("polygon"),
    generateGrid: () => { state.gridGenerated = true; recompute(); fitMission(); },
    enterEdit: () => { state.gridGenerated = false; pushUndo(); state.drawing = { kind: "polygon", finished: false }; recompute(); },
    showValidation: () => sheet.scrollTo("validation"),
    exportKmz: () => void exportKmz(),
    simulate: openSimulation
  });
  renderCta(wrap, spec);
}

let lastHintKey = "";
function refreshHint(): void {
  const bubble = document.getElementById("hintBubble")!;
  const txt = document.getElementById("hintText")!;
  let hint = "", key = "";
  if (state.drawing.kind === "polygon") {
    if (state.polygon.length === 0) { hint = "Click on the map to drop the first corner. You can add as many corners as you like."; key = "p0"; }
    else if (state.polygon.length < 3) { hint = `Click again to add a corner. ${3 - state.polygon.length} more before you can finish.`; key = "p<3"; }
    else { hint = "Double-click or press Enter to finish. Drag corners to refine. Right-click a corner to remove."; key = "p3+"; }
  } else if (state.drawing.kind === "freehand") {
    hint = "Press and hold to trace, release to finish. Lifting before 3 points cancels.";
    key = "freehand";
  } else if (state.drawing.kind === "rectangle") {
    hint = state.polygon.length === 0 ? "Click one corner of the rectangle." : "Click the opposite corner to finish.";
    key = "rect";
  } else if (state.drawing.kind === "circle") {
    hint = !state.poi ? "Click to set the center of the orbit." : "Click again to set the radius.";
    key = "circle";
  } else if (state.drawing.kind === "line") {
    hint = "Click to drop points. Double-click or press Enter to finish.";
    key = "line";
  } else if (state.drawing.kind === "poi") {
    hint = "Click anywhere on the map to place your point of interest.";
    key = "poi";
  } else if (hasGeometry() && state.gridGenerated && !state.placeholder) {
    hint = "Drag the rotation handle to align grid lines. Analyze the DJI waypoint folder when ready to export.";
    key = "ready";
  }
  if (!hint) { bubble.hidden = true; lastHintKey = ""; return; }
  if (key !== lastHintKey) {
    txt.textContent = hint;
    bubble.hidden = false;
    lastHintKey = key;
  }
}

// ============================================================ MODE / THEME

function refreshMode(): void {
  document.querySelectorAll<HTMLButtonElement>(".modeChip [data-mode]").forEach((b) => {
    b.classList.toggle("active", b.dataset.mode === state.uiMode);
  });
  document.body.dataset.theme = state.theme;
  document.body.dataset.basemap = state.basemap;
  const offlineGrid = document.getElementById("offlineMapGrid");
  if (offlineGrid) offlineGrid.hidden = state.basemap !== "offline";
}

function setUiMode(mode: UiMode): void {
  state.uiMode = mode;
  if (mode === "expert" && state.sheetMode === "collapsed") sheet.setMode("half");
  recompute();
}

function setBasemap(basemap: Basemap, reason?: string, rememberPreference = true): void {
  state.basemap = basemap;
  if (rememberPreference) state.preferredBasemap = basemap;
  if (basemap !== "offline") mapErrorCount = 0;
  map.setStyle(styleFor(basemap));
  saveState(state);
  refreshMode();
  if (basemap === "offline") {
    showLimitedBanner(true, reason ?? "Offline planning mode is active. GPS, coordinates, drawings, and mission validation remain available without internet.");
  } else {
    showLimitedBanner(false);
  }
}

function activateOfflineMap(reason: string): void {
  if (state.basemap !== "offline") setBasemap("offline", reason, false);
  else {
    refreshMode();
    showLimitedBanner(true, reason);
  }
}

// ============================================================ ACTION RESOLVERS

function resolveAction(action: string): void {
  if (action.startsWith("mark-reviewed:")) {
    recordAcknowledgement(action.slice("mark-reviewed:".length), "reviewed");
    return;
  }
  if (action.startsWith("accept-risk:")) {
    recordAcknowledgement(action.slice("accept-risk:".length), "accepted-risk");
    return;
  }
  if (action.startsWith("why:")) {
    const id = action.slice(4);
    const card = humanize(validation).find((c) => c.id === id);
    showToast(card?.why || "No additional context.");
    return;
  }
  switch (action) {
    case "import-placeholder": waypointAnalyzer.open(); break;
    case "verify-profile": waypointAnalyzer.open(); break;
    case "open-profile": setUiMode("expert"); sheet.setMode("full"); break;
    case "set-rc-rth": pushUndo(); state.settings.rc_lost_action = "goBack"; recompute(); showToast("Signal-loss action set to Return-to-Home."); break;
    case "focus-rth": sheet.scrollToControl("rth"); break;
    case "focus-altitude": sheet.scrollToControl("altitude"); break;
    case "focus-overlap": sheet.scrollToControl("overlap"); break;
    case "focus-speed": sheet.scrollToControl("speed"); break;
    case "focus-photo-capture": sheet.scrollTo("controls"); document.getElementById("captureSection")?.scrollIntoView({ behavior: "smooth", block: "center" }); break;
    case "focus-export": sheet.scrollTo("export"); document.getElementById("exportSection")?.scrollIntoView({ behavior: "smooth", block: "center" }); break;
    case "use-interval": pushUndo(); state.settings.capture_method = "interval"; state.settings.trigger_mode = "interval"; state.settings.manual_interval_required = true; recomputePhotoInterval(); recompute(); showToast("Switched to interval shooting."); break;
    case "capture-orthomosaic": applyCaptureMode("orthomosaic"); break;
    case "capture-video": applyCaptureMode("video"); break;
    case "capture-none": applyCaptureMode("none"); break;
    case "capture-expert": applyCaptureMode("expert"); break;
    case "use-safe-overlap": pushUndo(); state.settings.frontal_overlap = Math.max(state.settings.frontal_overlap, 0.80); state.settings.side_overlap = Math.max(state.settings.side_overlap, 0.75); recomputePhotoInterval(); recompute(); showToast("Orthomosaic-safe overlap applied."); break;
    case "use-photo-safe-speed": pushUndo(); state.settings.speed_mps = Math.min(state.settings.speed_mps, 4.5); recomputePhotoInterval(); recompute(); showToast("Photo-safe speed applied."); break;
    case "set-nadir": pushUndo(); state.settings.gimbal_pitch_deg = -90; recompute(); showToast("Camera set to nadir."); break;
    case "use-safe-photo-interval": pushUndo(); recomputePhotoInterval(); recompute(); showToast("Photo interval matched to overlap."); break;
    case "use-interval-capture": pushUndo(); state.settings.capture_method = "interval"; state.settings.trigger_mode = "interval"; state.settings.manual_interval_required = true; recomputePhotoInterval(); recompute(); showToast("Use DJI Fly interval shooting manually."); break;
    case "use-waypoint-capture": pushUndo(); state.settings.capture_method = "waypoint"; state.settings.trigger_mode = "waypoint"; state.settings.manual_interval_required = false; recompute(); showToast("Automatic WPML Take Photo actions selected."); break;
    case "simulate-no-camera": pushUndo(); state.settings.capture_method = "simulate"; state.settings.trigger_mode = "interval"; state.settings.manual_interval_required = false; recompute(); showToast("Simulation will show photo points without generating camera actions."); break;
    case "preset-standard-orthomosaic": applyCapturePreset("standard-orthomosaic"); break;
    case "preset-forest": applyCapturePreset("forest"); break;
    case "preset-agroforestry": applyCapturePreset("agroforestry"); break;
    case "preset-corridor": applyCapturePreset("corridor"); break;
    case "preset-oblique-3d": applyCapturePreset("oblique-3d"); break;
    case "start-draw-polygon": drawing.startTool("polygon"); break;
    case "edit-polygon": invalidateInstallPreview(); drawing.cancel(); state.gridGenerated = false; recompute(); break;
    case "ack-airspace": pushUndo(); state.preflight.airspace = true; recordAcknowledgement("airspace-not-checked", "reviewed", false); recompute(); break;
    case "ack-terrain": pushUndo(); state.preflight.terrain = true; recordAcknowledgement("terrain-uncertainty", "reviewed", false); recompute(); break;
    case "ack-battery": pushUndo(); state.preflight.battery = true; recordAcknowledgement("battery-plan-unconfirmed", "reviewed", false); recompute(); break;
    case "ack-bench": pushUndo(); state.preflight.bench = true; recordAcknowledgement("bench-test-missing", "reviewed", false); recompute(); break;
    case "ack-responsibility": pushUndo(); state.preflight.responsibility = true; recordAcknowledgement("pilot-authority-missing", "pilot-authority", false); state.pilotAuthorityConfirmed = true; recompute(); break;
    case "ack-same-controller": pushUndo(); state.preflight.sameController = true; recordAcknowledgement("same-controller-unconfirmed", "reviewed", false); recompute(); break;
    case "ack-obstacle": pushUndo(); state.settings.obstacle_avoidance_confirmed = true; recordAcknowledgement("obstacle-avoidance-unverified", "checked-in-dji-fly", false); recompute(); showToast("Obstacle avoidance marked checked in DJI Fly."); break;
    case "ack-manual-interval": pushUndo(); recordAcknowledgement("manual-interval-start-required", "reviewed", false); recompute(); showToast("Manual interval shooting plan recorded."); break;
    case "confirm-pilot-authority": pushUndo(); state.preflight.responsibility = true; state.pilotAuthorityConfirmed = true; recordAcknowledgement("pilot-authority-missing", "pilot-authority", false); recompute(); showToast("Pilot authority confirmed."); break;
    case "set-obstacle-bypass": pushUndo(); state.settings.obstacle_avoidance_mode = "bypass"; state.settings.obstacle_avoidance_confirmed = false; delete state.acknowledgements["obstacle-avoidance-unverified"]; recompute(); break;
    case "set-obstacle-brake": pushUndo(); state.settings.obstacle_avoidance_mode = "brake"; state.settings.obstacle_avoidance_confirmed = false; delete state.acknowledgements["obstacle-avoidance-unverified"]; recompute(); break;
    case "set-obstacle-off": pushUndo(); state.settings.obstacle_avoidance_mode = "off"; state.settings.obstacle_avoidance_confirmed = false; delete state.acknowledgements["obstacle-avoidance-unverified"]; recompute(); break;
    case "wind-low": pushUndo(); state.settings.wind_risk = "low"; recompute(); break;
  }
}

function recordAcknowledgement(id: string, decision: PilotAcknowledgement["decision"], alreadyPushed = true): void {
  if (!alreadyPushed) {
    // Caller already pushed undo because it changed another part of state.
  } else {
    pushUndo();
  }
  const issue = validation.issues.find((item) => item.acknowledgement_id === id || item.code === id);
  state.acknowledgements[id] = {
    id,
    decision,
    label: issue?.message ?? id,
    detail: issue?.consequence ?? issue?.solution ?? "Pilot reviewed this item.",
    created_at: new Date().toISOString()
  };
  recompute();
  showToast(decision === "accepted-risk" ? "Risk accepted and recorded in the export report." : "Review recorded in the export report.");
}

function applyCaptureMode(mode: "orthomosaic" | "video" | "none" | "expert"): void {
  pushUndo();
  state.settings.capture_mode = mode;
  if (mode === "orthomosaic") {
    state.settings.capture_method = recommendedCaptureMethod(state);
    state.settings.trigger_mode = state.settings.capture_method === "waypoint" ? "waypoint" : "interval";
    state.settings.manual_interval_required = state.settings.capture_method !== "waypoint";
    state.settings.gimbal_pitch_deg = -90;
    state.settings.frontal_overlap = Math.max(state.settings.frontal_overlap, 0.80);
    state.settings.side_overlap = Math.max(state.settings.side_overlap, 0.75);
    state.settings.speed_mps = Math.min(state.settings.speed_mps, 4.5);
    recomputePhotoInterval();
  } else if (mode === "video") {
    state.settings.capture_method = "simulate";
    state.settings.trigger_mode = "interval";
    state.settings.manual_interval_required = false;
  } else if (mode === "none") {
    state.settings.capture_method = "simulate";
    state.settings.manual_interval_required = false;
  } else {
    state.settings.capture_method = recommendedCaptureMethod(state);
    state.settings.trigger_mode = state.settings.capture_method === "waypoint" ? "waypoint" : "interval";
    state.settings.manual_interval_required = state.settings.capture_method !== "waypoint";
  }
  recompute();
}

function applyCapturePreset(key: string): void {
  const preset = CAPTURE_PRESETS.find((item) => item.key === key);
  if (!preset) return;
  pushUndo();
  if (preset.missionType) state.missionType = preset.missionType;
  state.settings.capture_mode = preset.capture_mode;
  state.settings.altitude_m = preset.altitude_m;
  state.settings.speed_mps = preset.speed_mps;
  state.settings.frontal_overlap = preset.frontal_overlap;
  state.settings.side_overlap = preset.side_overlap;
  state.settings.gimbal_pitch_deg = preset.gimbal_pitch_deg;
  state.settings.capture_method = preset.capture_mode === "orthomosaic" ? recommendedCaptureMethod(state) : "interval";
  state.settings.trigger_mode = state.settings.capture_method === "waypoint" ? "waypoint" : "interval";
  state.settings.manual_interval_required = state.settings.capture_method !== "waypoint";
  recomputePhotoInterval();
  applyAltitudeToGeometry();
  showToast(`${preset.label} preset applied.`);
}

function recomputePhotoInterval(): void {
  const camera = state.profile?.camera ?? state.camera;
  state.settings.photo_interval_sec = Number(recommendedPhotoIntervalSec(camera, state).toFixed(1));
}

// ============================================================ SEARCH

const searchInput = document.querySelector<HTMLInputElement>("#searchInput")!;
const searchResultsEl = document.querySelector<HTMLDivElement>("#searchResults")!;
const searchClearBtn = document.querySelector<HTMLButtonElement>("#searchClear")!;
let searchAborter: AbortController | null = null;

const runSearch = debounce(async (q: string) => {
  if (searchAborter) searchAborter.abort();
  if (!q.trim()) {
    searchResultsEl.hidden = true;
    searchResultsEl.innerHTML = "";
    return;
  }
  const coord = parseCoordinate(q);
  if (coord) { renderSearchResults([coord]); return; }
  if (!state.allowOnlineGeocoder) {
    renderSearchResults([], "Online search is off. Paste coordinates like “37.77, -122.49”, or enable in More.");
    return;
  }
  searchAborter = new AbortController();
  try {
    const results = await geocode(q, searchAborter.signal);
    renderSearchResults(results);
  } catch (err: unknown) {
    if ((err as Error).name === "AbortError") return;
    renderSearchResults([], "Search service unavailable. Try coordinates instead, e.g. “37.77, -122.49”.");
    showLimitedBanner(true);
  }
}, 220);

function renderSearchResults(results: SearchResult[], emptyText?: string): void {
  if (!results.length) {
    searchResultsEl.innerHTML = `<div class="searchEmpty">${emptyText ?? "No matches"}</div>`;
    searchResultsEl.hidden = false;
    return;
  }
  searchResultsEl.innerHTML = results.map((r, idx) => `
    <button class="searchResult" data-idx="${idx}">
      <span class="searchResultIcon">⌖</span>
      <span class="searchResultBody">
        <span class="searchResultTitle">${esc(r.title)}</span>
        <span class="searchResultSub">${esc(r.subtitle)}</span>
      </span>
    </button>
  `).join("");
  searchResultsEl.hidden = false;
  searchResultsEl.querySelectorAll<HTMLButtonElement>(".searchResult").forEach((btn) => {
    btn.addEventListener("click", () => {
      const r = results[Number(btn.dataset.idx)];
      map.flyTo({ center: [r.lon, r.lat], zoom: 17, duration: 800 });
      searchInput.value = r.title;
      searchResultsEl.hidden = true;
    });
  });
}

searchInput.addEventListener("input", (e) => {
  const v = (e.target as HTMLInputElement).value;
  searchClearBtn.hidden = !v;
  void runSearch(v);
});
searchInput.addEventListener("focus", () => {
  if (searchInput.value.trim()) searchResultsEl.hidden = false;
});
searchInput.addEventListener("keydown", (e) => {
  if (e.key === "Escape") { searchInput.value = ""; searchClearBtn.hidden = true; searchResultsEl.hidden = true; }
});
document.addEventListener("click", (e) => {
  if (!(e.target as HTMLElement).closest("#searchPanel")) searchResultsEl.hidden = true;
});
searchClearBtn.addEventListener("click", () => {
  searchInput.value = "";
  searchClearBtn.hidden = true;
  searchResultsEl.hidden = true;
  searchInput.focus();
});

// ============================================================ TOOLS DRAWER & POPOVERS

function buildToolsDrawer(): void {
  const drawer = document.getElementById("toolsDrawer")!;
  drawer.innerHTML = `
    <h4>Draw shapes</h4>
    <button class="toolItem" data-tool="polygon"><span class="toolIcon">▱</span><span class="toolBody"><span class="toolTitle">Polygon</span><span class="toolSub">Click corners, double-click to finish</span></span></button>
    <button class="toolItem" data-tool="rectangle"><span class="toolIcon">▭</span><span class="toolBody"><span class="toolTitle">Rectangle</span><span class="toolSub">Click two opposite corners</span></span></button>
    <button class="toolItem" data-tool="circle"><span class="toolIcon">○</span><span class="toolBody"><span class="toolTitle">Circle / orbit</span><span class="toolSub">Click center, then radius</span></span></button>
    <button class="toolItem" data-tool="freehand"><span class="toolIcon">∿</span><span class="toolBody"><span class="toolTitle">Freehand trace</span><span class="toolSub">Drag to outline, release to finish</span></span></button>
    <button class="toolItem" data-tool="line"><span class="toolIcon">↘</span><span class="toolBody"><span class="toolTitle">Line / route</span><span class="toolSub">Click points along the path</span></span></button>
    <button class="toolItem" data-tool="poi"><span class="toolIcon">◎</span><span class="toolBody"><span class="toolTitle">Point of interest</span><span class="toolSub">Single click to place</span></span></button>
    <h4>Mission</h4>
    <button class="toolItem" data-tool="forest-preset"><span class="toolIcon">⛰</span><span class="toolBody"><span class="toolTitle">Forest preset</span><span class="toolSub">High overlap, slow speed</span></span></button>
    <button class="toolItem" data-tool="open-project"><span class="toolIcon">↥</span><span class="toolBody"><span class="toolTitle">Open project / GeoJSON / KML</span><span class="toolSub">Continue an existing area</span></span></button>
    <button class="toolItem" data-tool="save-project"><span class="toolIcon">↧</span><span class="toolBody"><span class="toolTitle">Save project</span><span class="toolSub">Local JSON snapshot</span></span></button>
    <button class="toolItem danger" data-tool="reset-mission"><span class="toolIcon">⟲</span><span class="toolBody"><span class="toolTitle">Start over</span><span class="toolSub">Clear the current mission</span></span></button>
  `;
  drawer.querySelectorAll<HTMLButtonElement>("[data-tool]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const t = btn.dataset.tool!;
      drawer.hidden = true;
      const drawingTools: DrawingTool[] = ["polygon", "rectangle", "circle", "freehand", "line", "poi"];
      if (drawingTools.includes(t as DrawingTool)) drawing.startTool(t as DrawingTool);
      else if (t === "forest-preset") { pushUndo(); state.settings = { ...state.settings, ...FOREST_PRESET }; recompute(); showToast("Forest preset applied."); }
      else if (t === "open-project") document.getElementById("openProjectInput")!.click();
      else if (t === "save-project") downloadJson(`${state.settings.name}.project.json`, state);
      else if (t === "reset-mission") clearMission();
    });
  });
}

function clearMission(): void {
  pushUndo();
  state.polygon = [];
  state.centerline = [];
  state.manualPoints = [];
  state.poi = null;
  state.drawing = { kind: null, finished: false };
  state.gridGenerated = false;
  recompute();
}

document.getElementById("toolsBtn")!.addEventListener("click", (e) => {
  e.stopPropagation();
  const d = document.getElementById("toolsDrawer")!;
  d.hidden = !d.hidden;
});
document.addEventListener("click", (e) => {
  const t = e.target as HTMLElement;
  if (!t.closest("#toolsDrawer") && !t.closest("#toolsBtn")) {
    document.getElementById("toolsDrawer")!.hidden = true;
  }
});
document.getElementById("openProjectInput")!.addEventListener("change", (e) => {
  const f = (e.target as HTMLInputElement).files?.[0];
  if (f) void openProject(f);
});
document.getElementById("placeholderInput")!.addEventListener("change", (e) => {
  const f = (e.target as HTMLInputElement).files?.[0];
  if (f) void importPlaceholder(f);
});

document.getElementById("basemapBtn")!.addEventListener("click", () => {
  openMenu({
    anchor: document.getElementById("basemapBtn")!,
    align: "right",
    sections: [{
      title: "Basemap",
      items: ([
        ["satellite", "Satellite", "Aerial imagery"],
        ["hybrid", "Satellite + labels", "Imagery with place names"],
        ["streets", "Streets", "Vector street map"],
        ["topographic", "Topographic", "Elevation contours"],
        ["offline", "Offline mode", "No internet required"]
      ] as Array<[Basemap, string, string]>).map(([id, title, sub]) => ({
        label: title, sub, icon: state.basemap === id ? "●" : "○",
        action: () => setBasemap(id)
      } as MenuItem))
    }]
  });
});

document.getElementById("themeBtn")!.addEventListener("click", () => {
  state.theme = state.theme === "dark" ? "light" : "dark";
  recompute();
});

document.getElementById("moreBtn")!.addEventListener("click", () => {
  openMenu({
    anchor: document.getElementById("moreBtn")!,
    align: "right",
    sections: [
      {
        title: "Profile",
        items: [
          { label: "Analyze DJI waypoint folder", sub: "Folder or zip from DJI Fly", icon: "✓", action: () => waypointAnalyzer.open() }
        ]
      },
      {
        title: "Project",
        items: [
          { label: "Open project / GeoJSON / KML", icon: "↥", action: () => document.getElementById("openProjectInput")!.click() },
          { label: "Save project", icon: "↧", action: () => downloadJson(`${state.settings.name}.project.json`, state) },
          { label: "Simulate flight", icon: "▶", action: openSimulation, disabled: !state.gridGenerated },
          { label: "Reset panel position", icon: "↻", action: () => sheet.resetPosition() },
          { label: "Start over", icon: "⟲", destructive: true, action: clearMission }
        ]
      },
      {
        title: "Settings",
        items: [
          {
            label: state.allowOnlineGeocoder ? "Disable online search" : "Enable online search",
            sub: state.allowOnlineGeocoder ? "Currently using Nominatim" : "Coordinates only",
            icon: "⌕",
            action: () => { state.allowOnlineGeocoder = !state.allowOnlineGeocoder; saveState(state); showToast(state.allowOnlineGeocoder ? "Online search enabled." : "Online search disabled."); }
          }
        ]
      },
      {
        title: "About dronestrata",
        items: [
          {
            label: "Free software - AGPL-3.0-or-later",
            sub: "Source code and license on GitHub",
            icon: "◆",
            action: () => { window.open("https://github.com/aleff-ferreira/dronestrata", "_blank", "noopener"); }
          },
          {
            label: "Third-party notices",
            sub: "Licenses of bundled map libraries",
            icon: "§",
            action: () => { window.open("/assets/THIRD-PARTY-NOTICES.txt", "_blank", "noopener"); }
          }
        ]
      }
    ]
  });
});

document.querySelectorAll<HTMLButtonElement>(".modeChip [data-mode]").forEach((btn) => {
  btn.addEventListener("click", () => setUiMode(btn.dataset.mode as UiMode));
});

// right-rail
document.getElementById("zoomInBtn")!.addEventListener("click", () => map.zoomIn());
document.getElementById("zoomOutBtn")!.addEventListener("click", () => map.zoomOut());
document.getElementById("northBtn")!.addEventListener("click", () => map.easeTo({ bearing: 0, duration: 400 }));
document.getElementById("fitBtn")!.addEventListener("click", fitMission);
document.getElementById("locateBtn")!.addEventListener("click", () => locateUser(false));
document.getElementById("undoBtn")!.addEventListener("click", undo);
document.getElementById("redoBtn")!.addEventListener("click", redo);

// keyboard
window.addEventListener("keydown", (e) => {
  const tag = (e.target as HTMLElement)?.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA") {
    if (e.key === "Escape") (e.target as HTMLElement).blur();
    return;
  }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") { e.preventDefault(); undo(); return; }
  if ((e.ctrlKey || e.metaKey) && (e.key.toLowerCase() === "y" || (e.shiftKey && e.key.toLowerCase() === "z"))) { e.preventDefault(); redo(); return; }
  if (e.key === "Escape") { closeMenu(); drawing.cancel(); return; }
  if (e.key === "Backspace" && state.drawing.kind) { e.preventDefault(); drawing.popLastVertex(); return; }
  if (e.key === "Delete") { if (drawing.deleteSelected()) e.preventDefault(); return; }
  if (e.key === "Enter" && state.drawing.kind) { drawing.finish(); return; }
  if (e.key.toLowerCase() === "f") fitMission();
});

// online/offline detection
window.addEventListener("offline", () => activateOfflineMap("Browser is offline. Offline planning mode is active; use GPS or pasted coordinates to place the mission."));
window.addEventListener("online", () => {
  if (state.basemap === "offline" && state.preferredBasemap !== "offline") {
    setBasemap(state.preferredBasemap, undefined, false);
    showToast("Online map restored.");
  } else if (state.basemap !== "offline") {
    showLimitedBanner(false);
  } else {
    showLimitedBanner(true, "Offline planning mode is selected. Switch basemap when you want online imagery again.");
  }
});
window.addEventListener("message", (event) => {
  if (event.origin !== window.location.origin || event.source !== window.parent) return;
  if (event.data?.type !== "dronestrata:planner-visibility" || typeof event.data.visible !== "boolean") return;
  plannerActive = event.data.visible;
  if (plannerActive) {
    window.requestAnimationFrame(() => {
      if (!plannerActive) return;
      map.resize();
      applyPlannerViewport();
    });
  } else {
    stopUserLocationWatch();
  }
});

// ============================================================ SIMULATION

function openSimulation(): void {
  if (!state.gridGenerated || mission.waypoints.length < 2) {
    showToast("Generate a flight path first.");
    return;
  }
  if (simulator) { simulator.destroy(); simulator = null; }
  simulator = new MissionSimulator(map, mission);
  simulator.onUpdate(updateSimUi);
  document.getElementById("simBar")!.hidden = false;
  document.getElementById("simPlay")!.textContent = "⏸";
  simulator.reset();
  simulator.start();
}

function updateSimUi(s: SimulationStatus): void {
  document.getElementById("simElapsed")!.textContent = fmtDuration(s.elapsedSec);
  document.getElementById("simTotal")!.textContent = fmtDuration(s.totalSec);
  document.getElementById("simBattery")!.innerHTML = `<strong>${Math.round(s.battery)}%</strong>`;
  document.getElementById("simShots")!.textContent = `${s.imagesCaptured} / ${s.totalImages}`;
  const pct = s.totalDistance ? (s.distance / s.totalDistance) * 100 : 0;
  (document.getElementById("simProgressFill") as HTMLDivElement).style.width = `${pct}%`;
  if (!s.running && !s.paused && s.distance >= s.totalDistance) {
    document.getElementById("simPlay")!.textContent = "⟲";
  }
}

document.getElementById("simPlay")!.addEventListener("click", () => {
  if (!simulator) return;
  if (simulator.paused) { simulator.resume(); document.getElementById("simPlay")!.textContent = "⏸"; }
  else { simulator.pause(); document.getElementById("simPlay")!.textContent = "▶"; }
});
document.getElementById("simReset")!.addEventListener("click", () => {
  simulator?.reset();
  simulator?.start();
  document.getElementById("simPlay")!.textContent = "⏸";
});
document.getElementById("simClose")!.addEventListener("click", () => {
  simulator?.destroy();
  simulator = null;
  document.getElementById("simBar")!.hidden = true;
});

// ============================================================ KMZ / PROFILE

async function importPlaceholder(file: File): Promise<void> {
  try {
    const dataUrl = await readFileAsDataUrl(file);
    const contentBase64 = dataUrl.split(",", 2)[1] ?? "";
    const response = await fetch("/api/placeholder/import", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filename: file.name, content_base64: contentBase64 })
    });
    if (!response.ok) {
      const err = await response.json().catch(() => ({}));
      showToast(`Placeholder import failed: ${err.error ?? response.statusText}`);
      return;
    }
    const report = await response.json() as PlaceholderReport;
    pushUndo();
    state.placeholder = report;
    state.preflight.placeholder = true;
    recompute();
    showToast("DJI Fly placeholder imported.");
  } catch (err) {
    showToast(`Placeholder import failed: ${(err as Error).message}`);
  }
}

async function exportKmz(): Promise<void> {
  if (!mission.waypoints.length) {
    showToast("Generate a flight path before exporting.");
    return;
  }
  if (structuralBlockers().length) {
    showToast("Fix the structural mission errors before exporting; they cannot be overridden.");
    return;
  }
  let overrideReason: string | null = null;
  if (overridableBlockers().length) {
    overrideReason = await confirmOperatorOverride("export this mission");
    if (overrideReason === null) return;
  }
  try {
    const segmentedPayload = segmentedMissionSetToBackendSpec(state, mission);
    const packageOption = segmentedPayload || acquisitionManifest ? "audit" : state.exportPackage;
    const query = packageOption === "kmz"
      ? ""
      : packageOption === "instructions"
        ? "?package=instructions"
        : "?package=audit";
    const exportBody = (reason: string | null): string => JSON.stringify({
      ...(segmentedPayload ? segmentedPayload : { mission: missionToBackendSpec(state, mission) }),
      ...(acquisitionManifest ? { acquisition_manifest: acquisitionManifest } : {}),
      user_acknowledgements: state.acknowledgements,
      obstacle_avoidance: {
        mode: state.settings.obstacle_avoidance_mode,
        confirmed_in_dji_fly: state.settings.obstacle_avoidance_confirmed,
        encoded_in_kmz: state.settings.obstacle_avoidance_encoded,
        source: state.settings.obstacle_avoidance_source
      },
      pilot_authority_confirmed: state.pilotAuthorityConfirmed,
      export_package: packageOption,
      ...(reason ? { operator_override: { accepted: true, reason } } : {})
    });
    const send = (reason: string | null): Promise<Response> => fetch(`/api/export${query}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: exportBody(reason)
    });
    let response = await send(overrideReason);
    if (!response.ok) {
      let err = await response.json().catch(() => ({})) as { error?: string; error_code?: string; evidence?: { overridable_codes?: string[]; messages?: string[] } };
      // The server is the authority on validation. If it reports checks the local
      // validator missed, offer the same recorded-override flow and retry once.
      if (err.error_code === "flight.operator_override_required" && overrideReason === null) {
        const serverIssues = err.evidence?.messages?.length
          ? err.evidence.messages.map((message) => ({ message }))
          : (err.evidence?.overridable_codes ?? []).map((code) => ({ code, message: "Blocking validation check reported by the server." }));
        overrideReason = await confirmOperatorOverride("export this mission", serverIssues.length ? serverIssues : undefined);
        if (overrideReason === null) return;
        response = await send(overrideReason);
        if (!response.ok) err = await response.json().catch(() => ({}));
      }
      if (!response.ok) {
        showToast(`Export failed: ${err.error ?? "the KMZ could not be generated"}`);
        return;
      }
    }
    const blob = await response.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    // Name and toast follow the package that was actually requested: a
    // manifest-forced audit package must never masquerade as a bare KMZ.
    a.download = segmentedPayload
      ? `${state.settings.name}.segmented-missions.zip`
      : packageOption === "kmz"
        ? `${state.settings.name}.kmz`
        : `${state.settings.name}.export.zip`;
    a.click();
    URL.revokeObjectURL(url);
    showToast(segmentedPayload
      ? "Segmented mission package downloaded."
      : packageOption === "kmz"
        ? "KMZ downloaded."
        : acquisitionManifest
          ? "Audit package downloaded (includes acquisition manifest)."
          : "Export package downloaded.");
    showPostExportTutorial();
  } catch (err) {
    showToast(`Export failed: ${(err as Error).message}`);
  }
}

async function exportCapabilityProbe(): Promise<void> {
  if (!state.profile?.verified) {
    showToast("Analyze the DJI waypoint folder first so the probe uses this controller profile.");
    return;
  }
  const origin = mission.waypoints[0]?.point;
  if (!origin) {
    showToast("Generate a tiny safe test route first so the probe uses your intended test location.");
    return;
  }
  const minSpeed = state.profile.min_speed_mps ?? 1;
  const maxSpeed = state.profile.max_speed_mps ?? 10;
  const minAltitude = Math.max(state.profile.min_altitude_m ?? 20, state.settings.min_safe_altitude_m);
  const maxAltitude = Math.min(state.profile.max_regulatory_altitude_m ?? 120, state.settings.max_regulatory_altitude_m);
  const altitude = clampNumber(state.settings.altitude_m, minAltitude, maxAltitude);
  const speed = clampNumber(Math.min(state.settings.speed_mps, 3), minSpeed, maxSpeed);
  try {
    const response = await fetch("/api/export?package=audit", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        capability_probe: {
          name: `${state.settings.name}_device_capability_probe`,
          origin,
          altitude_m: altitude,
          speed_mps: speed,
          distance_interval_m: Math.max(5, Math.min(40, state.settings.photo_spacing_m ?? 15)),
          time_interval_s: Math.max(1, Math.min(10, state.settings.photo_interval_sec || 3))
        }
      })
    });
    if (!response.ok) {
      const err = await response.json().catch(() => ({}));
      showToast(`Probe export failed: ${err.error ?? response.statusText}`);
      return;
    }
    const blob = await response.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${state.settings.name}.device-capability-probe.zip`;
    a.click();
    URL.revokeObjectURL(url);
    showToast("Device capability probe package downloaded.");
  } catch (err) {
    showToast(`Probe export failed: ${(err as Error).message}`);
  }
}

function openInstallRootBrowser(): void {
  const existing = document.getElementById("serverPathPickerOverlay");
  if (existing) existing.remove();
  const overlay = document.createElement("div");
  overlay.id = "serverPathPickerOverlay";
  overlay.className = "modalOverlay";
  overlay.innerHTML = `
    <div class="modalCard serverPathPicker" role="dialog" aria-modal="true" aria-labelledby="serverPathPickerTitle">
      <div class="modalHeader">
        <div>
          <h2 id="serverPathPickerTitle" class="modalTitle">Choose waypoint folder visible to DroneStrata</h2>
          <p class="modalSubtitle">Find a server-visible waypoint folder, or select a Windows Android MTP phone folder that DroneStrata can stage and copy back through the Windows bridge.</p>
        </div>
        <button class="modalClose" id="serverPathPickerClose" aria-label="Close">x</button>
      </div>
      <div class="modalBody">
        <div class="pathPickerBar">
          <input id="serverPathPickerInput" value="${esc(state.installTool.waypointRoot || "")}" placeholder="/mnt/c/Users/.../Android/data/dji.go.v5/files/waypoint" />
          <button class="chipBtn" id="serverPathPickerGo">Open</button>
          <button class="chipBtn" id="serverPathAutoFind">Find automatically</button>
          <button class="primaryCta compact" id="serverPathPickerUse">Use current folder</button>
        </div>
        <div class="tinyHint strongHint">Find automatically checks WSL mounts, Windows drives, and Android phones visible under Windows This PC / Este Computador.</div>
        <div id="serverPathPickerMessage" class="tinyHint"></div>
        <div id="serverPathSuggestions" class="serverPathSuggestions"></div>
        <div class="serverPathGrid">
          <div>
            <h4>Known places</h4>
            <div id="serverPathRoots" class="serverPathList"></div>
          </div>
          <div>
            <h4>Folder contents</h4>
            <div id="serverPathEntries" class="serverPathList"></div>
          </div>
        </div>
      </div>
    </div>
  `;
  document.body.appendChild(overlay);
  const close = () => overlay.remove();
  overlay.addEventListener("click", (event) => { if (event.target === overlay) close(); });
  document.getElementById("serverPathPickerClose")?.addEventListener("click", close);
  document.getElementById("serverPathPickerGo")?.addEventListener("click", () => {
    const raw = (document.getElementById("serverPathPickerInput") as HTMLInputElement).value;
    const normalized = normalizeInstallRootInput(raw);
    (document.getElementById("serverPathPickerInput") as HTMLInputElement).value = normalized;
    if (looksLikeWindowsMtpPath(raw)) {
      showMtpPathGuidance(raw);
      const msg = document.getElementById("serverPathPickerMessage");
      if (msg) msg.textContent = "Windows MTP bridge path selected. Click Use current folder to scan it.";
      return;
    }
    void loadServerPath(normalized);
  });
  document.getElementById("serverPathAutoFind")?.addEventListener("click", () => void discoverInstallRoots());
  document.getElementById("serverPathPickerUse")?.addEventListener("click", () => {
    const rawPath = (document.getElementById("serverPathPickerInput") as HTMLInputElement).value;
    const selectedPath = normalizeInstallRootInput(rawPath);
    (document.getElementById("serverPathPickerInput") as HTMLInputElement).value = selectedPath;
    if (!selectedPath) {
      showToast("Choose a waypoint folder first.");
      return;
    }
    if (looksLikeWindowsMtpPath(rawPath)) showMtpPathGuidance(rawPath);
    pushUndo();
    state.installTool.waypointRoot = selectedPath;
    state.installTool.dryRunReport = null;
    state.installTool.lastInstallReport = null;
    recompute();
    close();
    void scanDjiFlyInstall();
  });
  void loadServerPath(state.installTool.waypointRoot || "");
}

async function loadServerPath(path: string): Promise<void> {
  const overlay = document.getElementById("serverPathPickerOverlay");
  if (!overlay) return;
  const input = overlay.querySelector<HTMLInputElement>("#serverPathPickerInput")!;
  const roots = overlay.querySelector<HTMLDivElement>("#serverPathRoots")!;
  const entries = overlay.querySelector<HTMLDivElement>("#serverPathEntries")!;
  const message = overlay.querySelector<HTMLDivElement>("#serverPathPickerMessage")!;
  if (looksLikeWindowsMtpPath(path)) {
    input.value = path.trim();
    message.textContent = "Windows MTP bridge path selected. Click Use current folder to scan it; DroneStrata will stage and verify it automatically.";
    return;
  }
  const normalizedPath = normalizeInstallRootInput(path);
  input.value = normalizedPath;
  message.textContent = "Loading folder...";
  try {
    const response = await fetch("/api/files/list", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: normalizedPath || undefined, kind: "waypoints" })
    });
    const data = await response.json();
    input.value = data.path || normalizedPath || "";
    message.textContent = data.error || (data.ok ? `${data.entries?.length ?? 0} visible item(s). Choose the waypoint folder itself, not only its parent.` : "Folder is not available to the server.");
    roots.innerHTML = (data.locations ?? []).map((item: any) => `
      <button class="serverPathItem" data-open-path="${esc(String(item.path))}" title="${esc(String(item.description ?? ""))}">
        <strong>${esc(String(item.label ?? "Location"))}</strong>
        <span>${esc(String(item.path ?? ""))}</span>
      </button>
    `).join("");
    const parent = data.parent ? `
      <button class="serverPathItem" data-open-path="${esc(String(data.parent))}">
        <strong>..</strong>
        <span>Parent folder</span>
      </button>
    ` : "";
    entries.innerHTML = data.ok
      ? parent + (data.entries ?? []).map((entry: any) => `
        <div class="serverPathEntryRow">
          <button class="serverPathItem" data-open-path="${esc(String(entry.path))}">
            <strong>${entry.is_dir ? "Folder" : "File"} · ${esc(String(entry.name))}</strong>
            <span>${esc(String(entry.kind ?? ""))}${entry.writable ? " · writable" : ""}</span>
          </button>
          ${entry.is_dir ? `<button class="miniChip" data-use-path="${esc(String(entry.path))}">Use</button>` : ""}
        </div>
      `).join("")
      : "";
    overlay.querySelectorAll<HTMLButtonElement>("[data-open-path]").forEach((button) => {
      button.addEventListener("click", () => void loadServerPath(button.dataset.openPath || ""));
    });
    overlay.querySelectorAll<HTMLButtonElement>("[data-use-path]").forEach((button) => {
      button.addEventListener("click", () => {
        input.value = button.dataset.usePath || "";
        message.textContent = "Folder selected. Click Use current folder to scan it.";
      });
    });
  } catch (err) {
    message.textContent = `Folder browser failed: ${(err as Error).message}`;
  }
}

async function discoverInstallRoots(): Promise<void> {
  const overlay = document.getElementById("serverPathPickerOverlay");
  if (!overlay) return;
  const input = overlay.querySelector<HTMLInputElement>("#serverPathPickerInput")!;
  const message = overlay.querySelector<HTMLDivElement>("#serverPathPickerMessage")!;
  const suggestions = overlay.querySelector<HTMLDivElement>("#serverPathSuggestions")!;
  message.textContent = "Searching WSL mounts, Windows drives, and connected Android phones...";
  suggestions.innerHTML = "";
  try {
    const response = await fetch("/api/waypoint/discover", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({})
    });
    const data = await response.json();
    const candidates = (Array.isArray(data.candidates) ? data.candidates : []).filter((item: any) => item.selectable !== false);
    message.textContent = candidates.length
      ? `Found ${candidates.length} waypoint location candidate(s). Choose one below.`
      : "No waypoint folder was found automatically. Keep the phone unlocked in file-transfer mode, or browse a mounted folder.";
    suggestions.innerHTML = candidates.length ? candidates.map((item: any, index: number) => `
      <button class="serverPathItem ${item.recommended ? "recommended" : ""}" data-discovered-path="${esc(String(item.path ?? ""))}" data-discovered-index="${index}">
        <strong>${esc(String(item.recommended ? "Recommended · " : ""))}${esc(String(item.label ?? "Waypoint folder"))}</strong>
        <span>${esc(String(item.path ?? item.wsl_path ?? item.windows_path ?? ""))}</span>
        <span>${esc(String(item.description ?? ""))}</span>
      </button>
    `).join("") : "";
    suggestions.querySelectorAll<HTMLButtonElement>("[data-discovered-path]").forEach((button) => {
      button.addEventListener("click", () => {
        input.value = button.dataset.discoveredPath || "";
        message.textContent = "Waypoint folder selected. Click Use current folder to scan it.";
      });
    });
  } catch (err) {
    message.textContent = `Automatic search failed: ${(err as Error).message}`;
  }
}

function prepareInstallRootBeforeServerCall(): boolean {
  const raw = state.installTool.waypointRoot;
  if (looksLikeWindowsMtpPath(raw)) {
    showToast("Using Windows MTP bridge: DroneStrata will stage the phone waypoint folder before scanning.");
    return false;
  }
  const normalized = normalizeInstallRootInput(raw);
  if (normalized !== raw.trim()) {
    state.installTool.waypointRoot = normalized;
    state.installTool.dryRunReport = null;
    state.installTool.lastInstallReport = null;
    recompute();
    showToast("Converted Windows drive path to its WSL /mnt path.");
  }
  return false;
}

function showMtpPathGuidance(rawPath: string): void {
  const existing = document.getElementById("mtpPathGuidanceOverlay");
  if (existing) existing.remove();
  const displayPath = rawPath.trim() || "Este Computador\\...\\Android\\data\\dji.go.v5\\files\\waypoint";
  const overlay = document.createElement("div");
  overlay.id = "mtpPathGuidanceOverlay";
  overlay.className = "modalOverlay";
  overlay.innerHTML = `
    <div class="modalCard mtpPathGuidance" role="dialog" aria-modal="true" aria-labelledby="mtpPathGuidanceTitle">
      <div class="modalHeader">
        <div>
          <h2 id="mtpPathGuidanceTitle" class="modalTitle">Android phone folder is not visible to WSL</h2>
          <p class="modalSubtitle">This is a Windows Portable Device/MTP path. DroneStrata can bridge it through Windows when PowerShell can see the phone.</p>
        </div>
        <button class="modalClose" id="mtpPathGuidanceClose" aria-label="Close">x</button>
      </div>
      <div class="modalBody">
        <div class="reportPlain compact">
          <p><strong>Path pasted:</strong> <code>${esc(displayPath)}</code></p>
          <p>DroneStrata will copy the phone waypoint folder into a Windows staging folder, run the normal dry-run/apply/verification there, then copy changed mission files back to the phone through Windows MTP.</p>
        </div>
        <ol class="mtpSteps">
          <li>Keep the phone unlocked and set USB mode to file transfer.</li>
          <li>Paste this MTP path in the waypoint folder field.</li>
          <li>Run <strong>Detect storage</strong> or <strong>Dry run</strong>. The report will show the staging path and MTP bridge status.</li>
          <li>Run <strong>Apply verified plan</strong>. DroneStrata updates the staged copy, copies the changed files back, and re-checks the phone copy. MTP cannot provide a restorable rollback backup.</li>
        </ol>
        <div class="tinyHint strongHint">If Windows stops exposing the phone to PowerShell, fall back to copying the waypoint folder to <code>/mnt/c/...</code>. The bridge never edits DJI capability files.</div>
        <div class="modalActions">
          <button class="chipBtn" id="mtpOpenBrowserBtn">Open server browser</button>
          <button class="primaryCta compact" id="mtpCloseBtn">Understood</button>
        </div>
      </div>
    </div>
  `;
  document.body.appendChild(overlay);
  const close = () => overlay.remove();
  overlay.addEventListener("click", (event) => { if (event.target === overlay) close(); });
  document.getElementById("mtpPathGuidanceClose")?.addEventListener("click", close);
  document.getElementById("mtpCloseBtn")?.addEventListener("click", close);
  document.getElementById("mtpOpenBrowserBtn")?.addEventListener("click", () => {
    close();
    openInstallRootBrowser();
  });
}

function installPayload(): object {
  const segmentedPayload = segmentedMissionSetToBackendSpec(state, mission);
  return {
    waypoint_root: state.installTool.waypointRoot,
    placeholder_selector: state.installTool.selectedPlaceholder || undefined,
    ...(segmentedPayload ?? { mission: missionToBackendSpec(state, mission) }),
    ...(acquisitionManifest ? { acquisition_manifest: acquisitionManifest } : {}),
    user_acknowledgements: state.acknowledgements,
    obstacle_avoidance: {
      mode: state.settings.obstacle_avoidance_mode,
      confirmed_in_dji_fly: state.settings.obstacle_avoidance_confirmed,
      encoded_in_kmz: state.settings.obstacle_avoidance_encoded,
      source: state.settings.obstacle_avoidance_source
    },
    pilot_authority_confirmed: state.pilotAuthorityConfirmed
  };
}

async function scanDjiFlyInstall(): Promise<void> {
  if (prepareInstallRootBeforeServerCall()) return;
  try {
    const response = await fetch("/api/install/scan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ waypoint_root: state.installTool.waypointRoot || undefined })
    });
    const report = await response.json();
    const firstRoot = Array.isArray(report.roots) ? report.roots[0] : null;
    const detectedMtpPath = typeof report.mtp_bridge?.mtp_path === "string" ? report.mtp_bridge.mtp_path : "";
    const analysisRoot = (
      typeof report.mtp_bridge?.mirror_wsl_path === "string"
        ? report.mtp_bridge.mirror_wsl_path
        : typeof firstRoot?.path === "string"
          ? firstRoot.path
          : ""
    );
    let waypointReport: WaypointDirectoryReport | null = null;
    let analysisError = "";
    if (analysisRoot) {
      try {
        const analysisResponse = await fetch("/api/waypoint/analyze", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ waypoint_root: analysisRoot, save_profile: true })
        });
        const analysis = await analysisResponse.json();
        if (!analysisResponse.ok) {
          throw new Error(analysis.error ?? `Waypoint analysis failed (HTTP ${analysisResponse.status}).`);
        }
        waypointReport = analysis as WaypointDirectoryReport;
      } catch (err) {
        analysisError = (err as Error).message;
      }
    }
    pushUndo();
    state.installTool.scanReport = report;
    state.installTool.dryRunReport = null;
    state.installTool.lastInstallReport = null;
    if (!state.installTool.waypointRoot) {
      if (detectedMtpPath) state.installTool.waypointRoot = detectedMtpPath;
      else if (firstRoot?.path) state.installTool.waypointRoot = firstRoot.path;
    }
    if (waypointReport) {
      adoptWaypointEvidence(
        waypointReport,
        waypointReport.profile ?? null,
        waypointReport.placeholder ?? null
      );
    }
    const refreshedMission = activeMission();
    const segmented = refreshedMission.settings.photo_action_strategy === "segmented_wpml_stop_and_shoot";
    const selected = (
      segmented ? firstRoot?.selected_companion_template : firstRoot?.selected_placeholder
    )?.folder_name;
    if (selected && !state.installTool.selectedPlaceholder) state.installTool.selectedPlaceholder = selected;
    recompute();
    showToast(
      analysisError
        ? `DJI Fly folder found, but controller-profile refresh failed: ${analysisError}`
        : waypointReport?.profile
          ? "DJI Fly folder found and Mini 5 Pro profile refreshed."
          : firstRoot
            ? "DJI Fly waypoint folder found."
            : "No waypoint folder detected. Paste the path or connect/copy storage."
    );
  } catch (err) {
    showToast(`Install scan failed: ${(err as Error).message}`);
  }
}

async function dryRunDjiFlyInstall(): Promise<void> {
  if (prepareInstallRootBeforeServerCall()) return;
  if (
    !state.installTool.waypointRoot.trim()
    || !state.installTool.scanReport
    || !state.waypointReport
    || !state.profile?.verified
  ) {
    await scanDjiFlyInstall();
    if (!state.installTool.waypointRoot.trim()) {
      showToast("No DJI Fly waypoint folder was found automatically. Connect the Android device in file-transfer mode or choose the folder.");
      return;
    }
  }
  if (!exportReady()) {
    showToast(
      !mission.waypoints.length
        ? "Generate a flight path before installing."
        : overridableBlockers().length && !structuralBlockers().length
          ? "Automatic install into DJI Fly requires a clean mission. Use Export with the recorded override to download the KMZ, then load it in DJI Fly manually."
          : "Resolve the blocking mission checks before installing."
    );
    return;
  }
  try {
    const response = await fetch("/api/install/dry-run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(installPayload())
    });
    const report = await response.json();
    pushUndo();
    state.installTool.dryRunReport = report;
    state.installTool.lastInstallReport = null;
    if (report.placeholder?.folder_name) state.installTool.selectedPlaceholder = report.placeholder.folder_name;
    recompute();
    const readyMessage = report.install_mode === "add_mission_set"
      ? `Import preview ready for ${report.planned_missions?.length ?? 0} new DJI missions.`
      : "Dry run ready. Review the planned backup and replace actions.";
    showToast(report.ok ? readyMessage : `Dry run needs attention: ${(report.errors ?? [report.error ?? "check the report"])[0]}`);
  } catch (err) {
    showToast(`Dry run failed: ${(err as Error).message}`);
  }
}

async function applyDjiFlyInstall(): Promise<void> {
  if (prepareInstallRootBeforeServerCall()) return;
  if (!state.installTool.waypointRoot.trim()) {
    showToast("Prepare the automatic import first so DroneStrata can bind the detected Android waypoint folder.");
    return;
  }
  if (!exportReady()) {
    showToast(
      !mission.waypoints.length
        ? "Generate a flight path before installing."
        : overridableBlockers().length && !structuralBlockers().length
          ? "Automatic install into DJI Fly requires a clean mission. Use Export with the recorded override to download the KMZ, then load it in DJI Fly manually."
          : "Resolve the blocking mission checks before installing."
    );
    return;
  }
  const preview = state.installTool.dryRunReport;
  const planId = typeof preview?.plan_id === "string" ? preview.plan_id : "";
  const expiresAt = typeof preview?.expires_at === "string" ? Date.parse(preview.expires_at) : Number.NaN;
  if (!preview?.ok || !planId) {
    showToast("Preview the exact DJI Fly changes before installing this mission.");
    return;
  }
  if (Number.isFinite(expiresAt) && expiresAt <= Date.now()) {
    state.installTool.dryRunReport = null;
    recompute();
    showToast("The install preview expired. Preview the current mission and controller folder again.");
    return;
  }
  try {
    const response = await fetch("/api/install/apply", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...installPayload(), plan_id: planId })
    });
    const report = await response.json();
    pushUndo();
    state.installTool.lastInstallReport = report;
    state.installTool.dryRunReport = null;
    if (report.placeholder?.folder_name) state.installTool.selectedPlaceholder = report.placeholder.folder_name;
    recompute();
    if (report.ok) {
      showToast(report.install_mode === "add_mission_set"
        ? `${report.added_missions?.length ?? 0} mission parts added and verified. Open DJI Fly and inspect them before flight.`
        : "Mission installed and verified. Open DJI Fly and inspect it before flight.");
    } else if (report.rolled_back) {
      showToast(`Install failed and rollback completed: ${report.error ?? "check report"}`);
    } else {
      showToast(`Install failed: ${report.error ?? (report.errors ?? ["check report"])[0]}`);
    }
  } catch (err) {
    showToast(`Install failed: ${(err as Error).message}`);
  }
}

function showPostExportTutorial(): void {
  const existing = document.getElementById("postExportModal");
  if (existing) existing.remove();
  const segmented = mission.settings.photo_action_strategy === "segmented_wpml_stop_and_shoot";
  const segmentedSet = segmentedMissionSetToBackendSpec(state, mission) as any;
  const segmentCount = Number(segmentedSet?.mission_set?.segment_count ?? 1);
  const modal = document.createElement("div");
  modal.id = "postExportModal";
  modal.className = "postExportModal";
  modal.innerHTML = `
    <div class="postExportPanel" role="dialog" aria-modal="true" aria-labelledby="postExportTitle">
      <button class="closeBtn" id="postExportClose" aria-label="Close">✕</button>
      <h2 id="postExportTitle">How to load this mission in DJI Fly</h2>
      <p>${segmented
        ? `Keep the downloaded package as the aggregate audit trail. Use DroneStrata's automatic importer to add all ${segmentCount} numbered DJI mission entries, then inspect them in DJI Fly.`
        : "Use the downloaded package as an audit trail. Replace only the placeholder KMZ you backed up, then inspect the mission in DJI Fly before flight."}</p>
      ${state.settings.capture_method === "interval" ? `<p class="tinyHint"><strong>Photo capture note:</strong> this KMZ does not press the shutter. Set DJI Fly interval shooting to ${state.settings.photo_interval_sec.toFixed(1)} s, confirm storage/free space, start interval shooting, then start the waypoint mission.</p>` : ""}
      ${state.settings.capture_method === "waypoint" ? `<p class="tinyHint"><strong>Automatic photo note:</strong> this KMZ contains WPML Take Photo action groups. Inspect them in DJI Fly and confirm camera mode, storage target, free space, and every Take Photo action before flight.</p>` : ""}
      <div class="tutorialTabs">
        <button class="miniChip active" data-modal-tab="usb">DJI RC 2 via USB</button>
        <button class="miniChip" data-modal-tab="microsd">microSD/file manager</button>
        <button class="miniChip" data-modal-tab="phone">phone/tablet DJI Fly</button>
      </div>
      <div class="tutorialPanel" data-modal-panel="usb">
        ${segmented ? `<ol>
          <li>Keep the Android device unlocked and connected in file-transfer mode.</li>
          <li>In the planner, click <strong>Prepare automatic import</strong>; DroneStrata searches for <code>Android/data/dji.go.v5/files/waypoint</code>.</li>
          <li>Review the dry run, then add all ${segmentCount} fresh mission entries.</li>
          <li>Reopen DJI Fly and verify every numbered part before flying them in order.</li>
        </ol>` : `<ol>
          <li>Create and save a small temporary waypoint mission in DJI Fly.</li>
          <li>Connect the controller/device by USB and open <code>Android/data/dji.go.v5/files/waypoint</code>.</li>
          <li>Find the newest random-ID mission folder, back up the original KMZ, rename the generated KMZ to match, and replace only that KMZ.</li>
          <li>Reopen DJI Fly, load the saved waypoint mission, and verify the preview updates.</li>
        </ol>`}
      </div>
      <div class="tutorialPanel" data-modal-panel="microsd" hidden>
        <ol>
          <li>Use the controller file manager or microSD workflow to copy the waypoint folder or generated KMZ.</li>
          <li>Do not edit capability JSON files directly.</li>
          <li>If the old preview remains, close DJI Fly and reopen the saved mission.</li>
        </ol>
      </div>
      <div class="tutorialPanel" data-modal-panel="phone" hidden>
        <ol>
          <li>Use the same phone/tablet DJI Fly environment that supplied the verified waypoint folder.</li>
          <li>If Android scoped storage hides the folder, copy through USB, use a file manager, or zip the waypoint directory manually.</li>
        </ol>
      </div>
      <div class="installChecklist">
        ${[
          "Check altitude, speed, gimbal, and camera capture.",
          state.settings.capture_method === "interval" ? `Set DJI Fly interval shooting to ${state.settings.photo_interval_sec.toFixed(1)} s and start it before the waypoint mission.` : "Confirm every automatic Take Photo action in DJI Fly preview.",
          "Check camera storage target and free space.",
          "Check obstacle avoidance, RTH, battery, and route preview.",
          ...(segmented ? ["Confirm the numbered parts are complete and fly them in order, retaining boundary-overlap photos."] : []),
          "Fly the first operational run conservatively with manual abort available."
        ].map((item, index) => `<label><input type="checkbox" data-post-check="${index}" /> <span>${esc(item)}</span></label>`).join("")}
      </div>
    </div>
  `;
  document.body.appendChild(modal);
  document.getElementById("postExportClose")?.addEventListener("click", () => modal.remove());
  modal.querySelectorAll<HTMLButtonElement>("[data-modal-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.modalTab!;
      modal.querySelectorAll<HTMLButtonElement>("[data-modal-tab]").forEach((item) => item.classList.toggle("active", item === btn));
      modal.querySelectorAll<HTMLElement>("[data-modal-panel]").forEach((panel) => {
        panel.hidden = panel.dataset.modalPanel !== target;
      });
    });
  });
}

async function loadBackendProfile(): Promise<void> {
  try {
    const response = await fetch("/api/profile");
    if (!response.ok) return;
    const profile = await response.json();
    const hadVerifiedTakePhoto = Boolean(state.profile?.action_support?.takePhoto);
    state.profile = profile;
    if (profile.camera) state.camera = profile.camera;
    if (!hadVerifiedTakePhoto && profile.action_support?.takePhoto && state.settings.capture_mode === "orthomosaic") {
      state.settings.capture_method = "waypoint";
      state.settings.trigger_mode = "waypoint";
      state.settings.manual_interval_required = false;
    }
    recompute();
  } catch {
    /* backend not running — local UI still works */
  }
}

// ============================================================ PROJECT IMPORT

async function openProject(file: File): Promise<void> {
  const text = await readFile(file);
  if (file.name.endsWith(".kml")) {
    const parser = new DOMParser();
    const doc = parser.parseFromString(text, "application/xml");
    const coords = [...doc.querySelectorAll("coordinates")]
      .flatMap((node) => (node.textContent ?? "").trim().split(/\s+/))
      .map((item) => item.split(","))
      .filter((parts) => parts.length >= 2)
      .map(([lon, lat]) => ({ lon: Number(lon), lat: Number(lat), alt_m: state.settings.altitude_m }))
      .filter((p) => Number.isFinite(p.lat) && Number.isFinite(p.lon));
    pushUndo();
    state.polygon = coords;
    state.gridGenerated = coords.length >= 3;
    recompute();
    fitMission();
    return;
  }
  const data = JSON.parse(text);
  if (data.version === 1 && data.settings) {
    pushUndo();
    Object.assign(state, { ...createDefaultState(), ...data });
    invalidateInstallPreview();
    recompute();
    fitMission();
    return;
  }
  const features = data.type === "FeatureCollection" ? data.features : data.type === "Feature" ? [data] : [];
  const firstPolygon = features.find((f: any) => f.geometry?.type === "Polygon");
  const firstLine = features.find((f: any) => f.geometry?.type === "LineString");
  pushUndo();
  if (firstPolygon) {
    state.polygon = firstPolygon.geometry.coordinates[0].slice(0, -1).map(([lon, lat]: [number, number]) => ({ lon, lat, alt_m: state.settings.altitude_m }));
    state.gridGenerated = true;
    state.missionType = "polygon_grid";
  } else if (firstLine) {
    state.centerline = firstLine.geometry.coordinates.map(([lon, lat]: [number, number]) => ({ lon, lat, alt_m: state.settings.altitude_m }));
    state.missionType = "corridor";
    state.gridGenerated = true;
  }
  recompute();
  fitMission();
}

// ============================================================ MISC

function fitMission(): void {
  const points = [
    ...state.polygon,
    ...state.centerline,
    ...state.manualPoints,
    ...(state.poi ? [state.poi] : []),
    ...mission.waypoints.map((wp) => wp.point)
  ];
  if (!points.length) return;
  const bounds = new LngLatBounds();
  points.forEach((p) => bounds.extend([p.lon, p.lat]));
  map.fitBounds(bounds, {
    padding: { top: 120, bottom: 280, left: 120, right: 120 },
    maxZoom: 19,
    duration: 700
  });
}

function applyPlannerViewport(): void {
  if (!plannerActive || !plannerViewportReady) return;
  if (!shouldAutoLocate(state)) {
    fitMission();
    return;
  }
  followUserLocation = true;
  if (userLocation) {
    centerMapOnUserLocation(false);
    startUserLocationWatch();
  } else {
    locateUser(true);
  }
}

function locateUser(automatic = false): void {
  const geolocation = navigator.geolocation;
  if (!geolocation) {
    const message = "This browser does not expose device location.";
    followUserLocation = false;
    setLocateButtonState("blocked");
    setLocationStatus(message, "blocked");
    showToast(message);
    return;
  }
  if (!window.isSecureContext) {
    const message = locationUnavailableMessage(null, false);
    followUserLocation = false;
    setLocateButtonState("blocked");
    setLocationStatus(message, "blocked");
    showToast(message);
    return;
  }

  if (locationRequestInFlight) {
    followUserLocation = true;
    return;
  }

  followUserLocation = true;
  locationRequestInFlight = true;
  setLocateButtonState("locating");
  setLocationStatus(automatic ? "Finding your current location..." : "Requesting high-accuracy device location...", "locating");
  if (!automatic) showToast("Requesting location permission from this browser.");

  geolocation.getCurrentPosition(
    (position) => {
      locationRequestInFlight = false;
      applyUserLocation(position, plannerActive && followUserLocation);
      if (plannerActive) startUserLocationWatch();
    },
    (error) => {
      locationRequestInFlight = false;
      followUserLocation = false;
      const message = locationUnavailableMessage(error, window.isSecureContext);
      setLocateButtonState("blocked");
      setLocationStatus(message, "blocked");
      showToast(message);
    },
    automatic ? STARTUP_LOCATION_OPTIONS : LOCATION_OPTIONS
  );
}

function startUserLocationWatch(): void {
  const geolocation = navigator.geolocation;
  if (!geolocation?.watchPosition) return;
  if (locationWatchId !== null) geolocation.clearWatch(locationWatchId);
  locationWatchId = geolocation.watchPosition(
    (position) => applyUserLocation(position, followUserLocation, false),
    (error) => {
      const message = locationUnavailableMessage(error, window.isSecureContext);
      setLocationStatus(message, "blocked");
      setLocateButtonState(userLocation ? "ready" : "blocked");
    },
    { ...LOCATION_OPTIONS, timeout: 30000 }
  );
}

function stopUserLocationWatch(): void {
  followUserLocation = false;
  if (locationWatchId === null) return;
  navigator.geolocation?.clearWatch(locationWatchId);
  locationWatchId = null;
}

function applyUserLocation(position: GeolocationPosition, centerMap: boolean, announceCenter = true): void {
  userLocation = fixFromPosition(position);
  refreshUserLocationLayer();
  const label = accuracyLabel(userLocation.accuracy_m);
  const precise = isPreciseLocation(userLocation);
  setLocateButtonState("ready");
  setLocationStatus(precise ? `GPS lock: ${label}` : `Location found: ${label}. Enable Precise location for tighter placement.`, precise ? "ready" : "coarse");
  if (centerMap) centerMapOnUserLocation(announceCenter);
}

function centerMapOnUserLocation(announceCenter: boolean): void {
  if (!userLocation) return;
  const label = accuracyLabel(userLocation.accuracy_m);
  const precise = isPreciseLocation(userLocation);
  map.flyTo({
    center: [userLocation.lon, userLocation.lat],
    zoom: Math.max(map.getZoom(), zoomForAccuracy(userLocation.accuracy_m)),
    duration: 850,
    essential: true
  });
  if (announceCenter) showToast(precise ? `Centered on your location (${label}).` : `Centered near your location (${label}).`);
}

function setLocateButtonState(status: "idle" | "locating" | "ready" | "blocked"): void {
  const btn = document.getElementById("locateBtn")!;
  btn.classList.toggle("locating", status === "locating");
  btn.classList.toggle("located", status === "ready");
  btn.classList.toggle("blocked", status === "blocked");
  btn.setAttribute("aria-busy", status === "locating" ? "true" : "false");
}

function setLocationStatus(message: string, status: "locating" | "ready" | "coarse" | "blocked"): void {
  const el = document.getElementById("locationStatus")!;
  el.hidden = false;
  el.dataset.status = status;
  el.textContent = message;
}

function showToast(message: string): void {
  const el = document.getElementById("toast")!;
  el.textContent = message;
  el.classList.add("show");
  window.setTimeout(() => el.classList.remove("show"), 2800);
}

function showLimitedBanner(visible: boolean, message?: string): void {
  const b = document.getElementById("limitedBanner")!;
  const text = document.getElementById("limitedText");
  if (text && message) text.textContent = message;
  else if (text && !visible) text.textContent = "Online maps unavailable. Working in offline planning mode.";
  b.hidden = !visible;
  state.onlineLimitedNotice = visible;
}

function fmtDuration(seconds: number): string {
  if (!Number.isFinite(seconds)) return "—";
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
}

function clampNumber(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  return Math.max(min, Math.min(max, value));
}

function esc(s: string): string {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" }[c]!));
}

// ============================================================ BOOT

setSheetHeight(168);
buildToolsDrawer();
refreshAll();
void loadBackendProfile();
