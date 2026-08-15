import { polygonAreaM2 } from "../core/geo";
import { isEvidenceOptimizedMissionSource } from "../core/mission";
import type { MissionPlan, MissionState, SheetPin, ValidationReport } from "../core/models";
import {
  CAPTURE_PRESETS,
  captureQuality,
  photoActionStrategyForMission,
  recommendedPhotoIntervalSec,
  waypointPhotoActionsVerified
} from "../core/capture";
import { Z, setSheetHeight } from "./layers";
import {
  categorize,
  exportChecklist,
  humanize,
  isKnownAction,
  readinessLabel,
  readinessProgress,
  readinessState,
  type FriendlyWarning,
  type WarningCategory
} from "./warnings";

export type SheetMode = "collapsed" | "half" | "full" | "custom";

export interface SheetHost {
  state: MissionState;
  mission(): MissionPlan;
  validation(): ValidationReport;
  exportReady(): boolean;
  hasGeometry(): boolean;
  hasGrid(): boolean;
  setSetting(key: string, value: number | string): void;
  resolveAction(action: string): void;
  importPlaceholder(): void;
  exportKmz(): void;
  exportCapabilityProbe(): void;
  browseInstallRoot(): void;
  scanDjiFlyInstall(): void;
  dryRunDjiFlyInstall(): void;
  applyDjiFlyInstall(): void;
  setInstallRoot(path: string): void;
  setInstallPlaceholder(selector: string): void;
  simulate(): void;
  optimizeAcquisition?(): void;
  acquisitionSummary?(): Record<string, any> | null;
  downloadAcquisitionManifest?(): void;
  discardAcquisitionPlan?(): void;
  applyAltitude(): void;
  saveState(): void;
}

const SNAP_THRESHOLD_PX = 24;
const MIN_HEIGHT = 120;
const MIN_WIDTH = 280;
const MOBILE_SHEET_BREAKPOINT_PX = 720;

function presetHeights(): { collapsed: number; half: number; full: number } {
  if (isMobileSheetViewport()) {
    return {
      collapsed: 118,
      half: Math.min(430, Math.max(310, Math.round(window.innerHeight * 0.44))),
      full: window.innerHeight - 54
    };
  }
  return {
    collapsed: 168,
    half: Math.min(520, Math.round(window.innerHeight * 0.58)),
    full: window.innerHeight - 80
  };
}

function presetWidths(): { collapsed: number; half: number; full: number } {
  return {
    collapsed: 320,
    half: Math.min(420, Math.round(window.innerWidth * 0.32)),
    full: Math.min(560, Math.round(window.innerWidth * 0.45))
  };
}

export function isMobileSheetViewport(width = window.innerWidth): boolean {
  return width <= MOBILE_SHEET_BREAKPOINT_PX;
}

/**
 * Bottom sheet / side panel for mission settings.
 *
 * Behaviour rules (the bug fixes):
 *   1. The user-dragged size is the source of truth. We persist it in
 *      state.sheetCustomHeight (bottom pin) or state.sheetCustomWidth
 *      (left/right pin). Rerenders NEVER overwrite it.
 *   2. The "snap" presets are applied only when the user explicitly taps a
 *      snap chip OR when they release a drag within SNAP_THRESHOLD_PX of a
 *      preset. Otherwise the exact dragged size is preserved.
 *   3. Pinning to bottom / left / right rebuilds the layout once and remembers
 *      the choice. Map padding is updated so geometry stays visible.
 *   4. A "Reset panel position" option restores defaults.
 */
export class Sheet {
  private host: SheetHost;
  private openWizards = new Set<string>();
  private dragging = false;
  private dragStartCoord = 0;
  private dragStartSize = 0;
  private dragMoved = false;

  constructor(host: SheetHost) {
    this.host = host;
    this.bindHandle();
    window.addEventListener("resize", () => this.applyLayout());
    this.applyLayout();
  }

  setMode(mode: SheetMode): void {
    this.host.state.sheetMode = mode;
    if (mode !== "custom") {
      // Snap = wipe the custom override so the next render uses the preset.
      if (this.effectivePin() === "bottom") this.host.state.sheetCustomHeight = null;
      else this.host.state.sheetCustomWidth = null;
    }
    this.applyLayout();
    this.render();
    this.host.saveState();
  }

  setPin(pin: SheetPin): void {
    if (isMobileSheetViewport() && pin !== "bottom") pin = "bottom";
    this.host.state.sheetPin = pin;
    // Reset custom size when changing axis so the user starts from a sane preset.
    this.host.state.sheetCustomHeight = null;
    this.host.state.sheetCustomWidth = null;
    if (this.host.state.sheetMode === "custom") this.host.state.sheetMode = "half";
    this.applyLayout();
    this.render();
    this.host.saveState();
  }

  /** Restore the default bottom/half preset and forget custom sizes. */
  resetPosition(): void {
    this.host.state.sheetPin = "bottom";
    this.host.state.sheetMode = "half";
    this.host.state.sheetCustomHeight = null;
    this.host.state.sheetCustomWidth = null;
    this.applyLayout();
    this.render();
    this.host.saveState();
  }

  cycleMode(): void {
    // From whatever state, cycle through the named presets.
    const order: SheetMode[] = ["collapsed", "half", "full"];
    const cur = this.host.state.sheetMode;
    const idx = order.indexOf(cur as Exclude<SheetMode, "custom">);
    const next = order[(idx + 1) % order.length] ?? "half";
    this.setMode(next);
  }

  scrollTo(section: "validation" | "controls" | "export"): void {
    if (this.host.state.sheetMode === "collapsed") this.setMode("half");
    const anchor = section === "validation" ? "validationSection"
      : section === "export" ? "exportSection" : "controlsSection";
    requestAnimationFrame(() => {
      document.getElementById(anchor)?.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  }

  scrollToControl(card: string): void {
    if (this.host.state.sheetMode === "collapsed") this.setMode("half");
    requestAnimationFrame(() => {
      document.querySelector(`[data-card="${card}"]`)?.scrollIntoView({ behavior: "smooth", block: "center" });
    });
  }

  toggleWizard(id: string): void {
    if (this.openWizards.has(id)) this.openWizards.delete(id);
    else this.openWizards.add(id);
    this.render();
  }

  render(): void {
    const sheet = document.getElementById("sheet")!;
    const pin = this.effectivePin();
    sheet.dataset.mode = this.host.state.sheetMode;
    sheet.dataset.pin = pin;

    // Pinning to the side hides the collapsed-only summary affordance.
    const ready = this.host.exportReady();
    const r = readinessState(this.host.validation(), ready);
    const pill = document.getElementById("readinessPill")!;
    pill.dataset.state = r;
    document.getElementById("readinessText")!.textContent = readinessLabel(r, ready);
    document.getElementById("missionTitle")!.textContent = this.host.state.settings.name || "New mission";

    const body = document.getElementById("sheetBody")!;
    body.innerHTML = this.markup();
    this.bindBody();
    this.refreshSnapChips();

    // CRITICAL: applyLayout must run last so the explicit size takes precedence
    // over any CSS preset that data-mode would have triggered.
    this.applyLayout();
  }

  private refreshSnapChips(): void {
    document.querySelectorAll<HTMLButtonElement>("[data-sheet-snap]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.sheetSnap === this.host.state.sheetMode);
    });
    document.querySelectorAll<HTMLButtonElement>("[data-sheet-pin]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.sheetPin === this.effectivePin());
    });
  }

  private effectivePin(): SheetPin {
    return isMobileSheetViewport() ? "bottom" : this.host.state.sheetPin;
  }

  /** Apply the user's persisted size to the sheet element + CSS layer var. */
  private applyLayout(): void {
    const sheet = document.getElementById("sheet");
    if (!sheet) return;
    const pin = this.effectivePin();
    sheet.dataset.pin = pin;
    if (pin === "bottom") {
      const presets = presetHeights();
      const custom = this.host.state.sheetCustomHeight;
      const heightFromMode = this.host.state.sheetMode === "custom"
        ? custom
        : presets[this.host.state.sheetMode as Exclude<SheetMode, "custom">];
      const height = clamp(custom ?? heightFromMode ?? presets.half, MIN_HEIGHT, window.innerHeight - 80);
      sheet.style.height = `${height}px`;
      sheet.style.width = "";
      setSheetHeight(height);
    } else {
      const presets = presetWidths();
      const custom = this.host.state.sheetCustomWidth;
      const widthFromMode = this.host.state.sheetMode === "custom"
        ? custom
        : presets[this.host.state.sheetMode as Exclude<SheetMode, "custom">];
      const width = clamp(custom ?? widthFromMode ?? presets.half, MIN_WIDTH, Math.min(720, window.innerWidth - 80));
      sheet.style.width = `${width}px`;
      sheet.style.height = "";
      // When pinned to the side, no bottom overlay collision exists.
      setSheetHeight(0);
    }
  }

  private markup(): string {
    const summary = this.summaryStrip();
    const snapBar = this.snapBar();
    if (this.host.state.sheetMode === "collapsed" && this.host.state.sheetPin === "bottom") {
      return `${summary}${snapBar}
        <button class="collapseHint" id="expandSheetBtn">Tap to see warnings, controls, and export →</button>`;
    }
    return `
      ${summary}
      ${snapBar}
      ${this.compatibilityCenter()}
      ${this.captureSection()}
      ${this.controlsSection()}
      ${this.warningsSection()}
      ${this.exportSection()}
      ${this.advancedSection()}
    `;
  }

  private snapBar(): string {
    return `
      <div class="snapBar">
        <span class="snapLabel">Panel</span>
        <button data-sheet-snap="collapsed" class="miniChip">Min</button>
        <button data-sheet-snap="half" class="miniChip">Mid</button>
        <button data-sheet-snap="full" class="miniChip">Max</button>
        <span class="snapDivider"></span>
        <span class="snapLabel">Pin</span>
        <button data-sheet-pin="bottom" class="miniChip" title="Pin to bottom">▽</button>
        <button data-sheet-pin="left" class="miniChip sidePinChip" title="Pin to left">◁</button>
        <button data-sheet-pin="right" class="miniChip sidePinChip" title="Pin to right">▷</button>
        <button id="sheetResetBtn" class="miniChip" title="Reset panel position">Reset</button>
      </div>
    `;
  }

  private summaryStrip(): string {
    const stats = this.host.mission().stats;
    const polyArea = this.host.state.polygon.length >= 3 ? this.areaFmt() : "—";
    return `
      <div class="summaryStrip">
        <div class="stat"><div class="label">Area</div><div class="value">${polyArea}</div></div>
        <div class="stat"><div class="label">GSD</div><div class="value">${fmt(stats?.gsd_cm_px, 2)}<span class="sub"> cm/px</span></div></div>
        <div class="stat"><div class="label">Photos</div><div class="value">${stats?.estimated_image_count ?? 0}</div></div>
        <div class="stat"><div class="label">Distance</div><div class="value">${fmt(stats?.estimated_distance_m, 0, " m")}</div></div>
        <div class="stat"><div class="label">Flight time</div><div class="value">${fmt(stats?.estimated_flight_time_min)}<span class="sub"> min</span></div></div>
        <div class="stat"><div class="label">Batteries</div><div class="value">${stats?.battery_segments ?? 1}</div></div>
      </div>
    `;
  }

  private compatibilityCenter(): string {
    const report = this.host.state.waypointReport;
    const states = [
      ["Folder analyzed", report?.states.folder_analyzed.complete ?? false, report?.states.folder_analyzed.next_action ?? "Analyze folder"],
      ["Profile verified", report?.states.profile_verified.complete ?? false, report?.states.profile_verified.next_action ?? "Verify profile"],
      ["Export ready", this.host.exportReady(), this.host.exportReady() ? "Ready" : "Complete validation"]
    ] as const;
    const score = report?.compatibility.score ?? 0;
    return `
      <section class="cardSection compatibilityCenter" id="compatibilityCenter">
        <h3>DJI readiness <span class="count">${score}/100</span></h3>
        <div class="compatStateGrid sheetCompat">
          ${states.map(([label, complete, next]) => `
            <div class="compatState ${complete ? "done" : "todo"}">
              <span class="compatDot">${complete ? "✓" : "!"}</span>
              <strong>${escape(label)}</strong>
              <span>${escape(complete ? "Complete" : next)}</span>
            </div>
          `).join("")}
        </div>
        ${report ? `
          <div class="reportPlain compact">
            ${report.plain_language.slice(0, this.host.state.uiMode === "beginner" ? 3 : 6).map((line) => `<p>${escape(line)}</p>`).join("")}
          </div>
        ` : `
          <div class="reportPlain compact"><p>This mission can be simulated, but flyable export needs a local scan of the DJI Fly waypoint folder.</p></div>
        `}
        <div class="vActions">
          <button class="vBtn primary" data-issue-action="verify-profile" data-card-id="compatibility-center">${report ? "Analyze again" : "Analyze waypoint folder"}</button>
          <button class="vBtn" id="capabilityProbeBtn" ${this.host.state.profile?.verified ? "" : "disabled"}>Export device capability probe</button>
          ${!this.host.state.preflight.sameController && report ? `<button class="vBtn" data-issue-action="ack-same-controller" data-card-id="compatibility-center">Confirm same controller</button>` : ""}
        </div>
        <p class="tinyHint">The probe creates tiny bench-load KMZ files for uncertain DJI Fly behavior such as interval triggers. It never edits controller capability files.</p>
      </section>
    `;
  }

  private captureSection(): string {
    const s = this.host.state.settings;
    const mission = this.host.mission();
    const stats = mission.stats;
    const evidenceOptimized = isEvidenceOptimizedMissionSource(mission.source);
    const camera = this.host.state.profile?.camera ?? this.host.state.camera;
    const quality = captureQuality(this.host.state, camera, mission.source);
    const interval = recommendedPhotoIntervalSec(camera, this.host.state);
    const waypointVerified = waypointPhotoActionsVerified(this.host.state);
    const strategy = photoActionStrategyForMission(mission, this.host.state, camera);
    const acquisition = this.host.acquisitionSummary?.() ?? null;
    // The manifest photograph count is the applied plan's authoritative count.
    const photoCount = evidenceOptimized && acquisition
      ? Number(acquisition.photograph_count)
      : stats?.estimated_image_count ?? 0;
    const segmentNote = strategy.key === "segmented_wpml_stop_and_shoot"
      ? `${strategy.segmentCount ?? 1} mission files, max ${strategy.segmentWaypointLimit ?? strategy.maxWaypoints} photo waypoints each`
      : null;
    const methodLabel = s.capture_method === "waypoint"
      ? strategy.key === "segmented_wpml_stop_and_shoot" ? "Automatic segmented WPML shutter actions" : "Automatic WPML shutter actions"
      : s.capture_method === "simulate"
        ? "No photo action"
        : "Manual DJI Fly interval shooting";
    const modes = [
      ["orthomosaic", "Take photos for orthomosaic", "Systematic overlapping still photos"],
      ["video", "Record video", "Flight path only; not an orthomosaic"],
      ["none", "No camera action", "Navigation, rehearsal, or inspection only"],
      ["expert", "Expert custom actions", "Raw WPML action planning"]
    ] as const;
    return `
      <section class="cardSection captureSection" id="captureSection">
        <h3>Photo capture <span class="count">${quality.label}</span></h3>
        <div class="captureHero ${quality.status}">
          <div>
            <div class="captureTitle">Take photos for orthomosaic</div>
            <div class="captureDetail">Orthophotos require systematic overlapping photos along every flight line.</div>
          </div>
          <button class="primaryCta compact success" data-issue-action="capture-orthomosaic" data-card-id="capture-section">Take photos automatically</button>
        </div>
        <div class="captureModeGrid">
          ${modes.map(([mode, label, detail]) => `
            <button class="captureMode ${s.capture_mode === mode ? "active" : ""}" data-issue-action="capture-${mode === "none" ? "none" : mode}" data-card-id="capture-section">
              <strong>${escape(label)}</strong>
              <span>${escape(detail)}</span>
            </button>
          `).join("")}
        </div>
        ${s.capture_mode === "orthomosaic" ? `
          <div class="controlCard acquisitionOptimizerCard" data-card="acquisition-optimizer">
            <div class="ctrlLabel">Evidence-driven acquisition</div>
            <div class="ctrlValue">${acquisition ? `${Number(acquisition.level_count)} level${Number(acquisition.level_count) === 1 ? "" : "s"} · ${Number(acquisition.photograph_count)} photos` : "Optimize camera network"}</div>
            <div class="ctrlHint">Searches altitude, overlap, headings, offsets, guard bands, and oblique ties under the 250 m hard ceiling. Requested product quality is never relaxed to make a sparse plan pass.</div>
            <div class="vActions">
              <button class="vBtn primary" id="optimizeAcquisitionBtn" ${this.host.state.polygon.length >= 3 ? "" : "disabled"}>${acquisition ? "Re-optimize" : "Optimize acquisition"}</button>
              ${acquisition ? `<button class="vBtn" id="downloadAcquisitionManifestBtn">Download manifest</button>` : ""}
              ${acquisition ? `<button class="vBtn" id="discardAcquisitionPlanBtn" title="Return to the locally generated route; the export then carries no acquisition manifest or evidence claim">Discard plan</button>` : ""}
            </div>
            ${acquisition ? `<div class="tinyHint strongHint">Target: ${escape(String(acquisition.target_product_tier).replaceAll("_", " "))}. Selected ${Number(acquisition.level_count)} level(s), ${Number(acquisition.oblique_tie_count)} oblique ties, ${Math.round(Number(acquisition.flight_distance_m))} m route. These are planning proxies; reconstruction QA still decides the delivered tier.</div>` : ""}
          </div>
          <div class="capturePlanGrid">
            <div class="captureMetric"><span>Capture method</span><strong>${escape(methodLabel)}</strong></div>
            <div class="captureMetric"><span>Photos</span><strong>${photoCount}</strong></div>
            <div class="captureMetric"><span>Capture points</span><strong>${strategy.capturePointCount}</strong></div>
            ${segmentNote ? `<div class="captureMetric highlight"><span>DJI Fly package</span><strong>${escape(segmentNote)}</strong></div>` : ""}
            <div class="captureMetric"><span>GSD</span><strong>${fmt(stats?.gsd_cm_px, 2)} cm/px</strong></div>
            <div class="captureMetric"><span>Line spacing</span><strong>${fmt(stats?.line_spacing_m, 1, " m")}</strong></div>
            <div class="captureMetric"><span>Photo spacing</span><strong>${fmt(stats?.capture_spacing_m, 1, " m")}</strong></div>
            <div class="captureMetric"><span>Memory estimate</span><strong>${fmt(stats?.memory_estimate_mb, 0, " MB")}</strong></div>
          </div>
          ${evidenceOptimized ? `
          <div class="tinyHint strongHint">DJI Fly interval timer does not apply: the evidence-optimized plan uses stop-and-shoot waypoint capture actions.</div>
          ` : `
          <div class="controlCard compactControl" data-card="photo-interval">
            <div class="ctrlLabel">DJI Fly interval timer</div>
            <div class="ctrlValue">${s.photo_interval_sec.toFixed(1)}<span class="unit">s</span></div>
            <div class="ctrlHint">Use this value in DJI Fly when interval shooting is selected.</div>
            <input type="range" min="1" max="10" step="0.5" value="${s.photo_interval_sec}" data-control="photo_interval_sec" />
          </div>
          `}
          <div class="ctrlLabel">Take photos automatically</div>
          <div class="captureChoice">
            <button class="miniChip ${s.capture_method === "waypoint" ? "active" : ""}" data-issue-action="use-waypoint-capture" data-card-id="capture-section">Automatic WPML shutter actions</button>
            <button class="miniChip ${s.capture_method === "interval" ? "active" : ""}" data-issue-action="use-interval-capture" data-card-id="capture-section">Manual DJI Fly interval shooting</button>
            <button class="miniChip ${s.capture_method === "simulate" ? "active" : ""}" data-issue-action="simulate-no-camera" data-card-id="capture-section">No photo action</button>
          </div>
          ${s.capture_method === "waypoint" ? `
            <div class="controlCard compactControl" data-card="hover-before-photo">
              <div class="ctrlLabel">Hover before photo</div>
              <div class="ctrlValue">${s.hover_before_photo_sec.toFixed(1)}<span class="unit">s</span></div>
              <div class="ctrlHint">Stop-and-shoot actions are deterministic but slower and waypoint-heavy. Keep 0 unless DJI Fly preview or the mission design requires a pause.</div>
              <input type="range" min="0" max="5" step="0.5" value="${s.hover_before_photo_sec}" data-control="hover_before_photo_sec" />
            </div>
          ` : ""}
          <div class="tinyHint">
            ${escape(strategy.label)}: ${escape(strategy.reason)}
            Recommended interval now: ${interval.toFixed(1)} s.
            ${waypointVerified ? "WPML takePhoto is verified from imported DJI Fly files for this profile." : "takePhoto was not observed in the imported DJI Fly files; automatic export still writes official WPML Take Photo actions."}
          </div>
          ${quality.reasons.length ? `<ul class="captureReasons">${quality.reasons.map((reason) => `<li>${escape(reason)}</li>`).join("")}</ul>` : ""}
        ` : `
          <div class="tinyHint">This choice will not create overlapping still photos for orthomosaic processing.</div>
        `}
        <div class="presetStrip">
          ${CAPTURE_PRESETS.map((preset) => `
            <button class="miniChip" title="${escape(preset.rationale)}" data-issue-action="preset-${preset.key}" data-card-id="capture-section">${escape(preset.label)}</button>
          `).join("")}
        </div>
      </section>
    `;
  }

  private areaFmt(): string {
    const a = polygonAreaM2(this.host.state.polygon);
    if (!a) return "—";
    if (a >= 10_000) return `${(a / 10_000).toFixed(2)} ha`;
    return `${a.toFixed(0)} m²`;
  }

  private controlsSection(): string {
    const s = this.host.state.settings;
    const isExpert = this.host.state.uiMode === "expert";
    const isStandardOrExpert = this.host.state.uiMode !== "beginner";
    const profile = this.host.state.profile;
    const limits = this.host.state.waypointReport?.derived_limits ?? {};
    const altitudeMin = Math.max(1, profile?.min_altitude_m ?? 20);
    const altitudeMax = Math.min(500, profile?.max_regulatory_altitude_m ?? s.max_regulatory_altitude_m);
    const speedMin = profile?.min_speed_mps ?? 1;
    const speedMax = profile?.max_speed_mps ?? 10;
    const gimbalMin = Number.isFinite(Number(limits.gimbal_pitch_min_deg)) ? Number(limits.gimbal_pitch_min_deg) : -90;
    const gimbalMax = Number.isFinite(Number(limits.gimbal_pitch_max_deg)) ? Number(limits.gimbal_pitch_max_deg) : 0;
    const obstacleOptions = Array.isArray(limits.obstacle_avoidance_options) ? limits.obstacle_avoidance_options.map(String) : [];
    const obstacleEvidence = obstacleOptions.length
      ? `Options observed in imported capability files: ${obstacleOptions.join(", ")}.`
      : "No obstacle-avoidance capability file was found. Check the selected mode in DJI Fly before takeoff.";
    return `
      <section class="cardSection" id="controlsSection">
        <h3>Mission settings</h3>
        <div class="controlGrid">
          <div class="controlCard" data-card="altitude">
            <div class="ctrlLabel">How high should the drone fly?</div>
            <div class="ctrlValue">${s.altitude_m.toFixed(0)}<span class="unit">m AGL</span></div>
            <div class="ctrlHint">Above takeoff. Higher = wider footprint, lower detail.</div>
            <input type="range" min="${altitudeMin}" max="${altitudeMax}" step="1" value="${s.altitude_m}" data-control="altitude_m" />
            <div class="ctrlChips">
              ${[40, 60, 80, 100].map((v) => `<button class="miniChip ${s.altitude_m === v ? "active" : ""}" data-set="altitude_m:${v}">${v} m</button>`).join("")}
            </div>
          </div>
          <div class="controlCard" data-card="overlap">
            <div class="ctrlLabel">How much photo overlap?</div>
            <div class="ctrlValue">${Math.round(s.frontal_overlap * 100)}<span class="unit">% front · ${Math.round(s.side_overlap * 100)}% side</span></div>
            <div class="ctrlHint">Higher overlap = better photogrammetry, more photos.</div>
            <input type="range" min="60" max="92" step="1" value="${Math.round(s.frontal_overlap * 100)}" data-control="frontal_overlap_pct" />
            <input type="range" min="55" max="92" step="1" value="${Math.round(s.side_overlap * 100)}" data-control="side_overlap_pct" />
          </div>
          <div class="controlCard" data-card="direction">
            <div class="ctrlLabel">Which direction should the lines go?</div>
            <div class="ctrlValue">${Math.round(s.grid_angle_deg)}<span class="unit">°</span></div>
            <div class="ctrlHint">Drag the round handle on the map, or use this slider.</div>
            <div class="directionRow">
              <input type="range" min="0" max="180" step="1" value="${Math.round(s.grid_angle_deg)}" data-control="grid_angle_deg" />
              <div class="directionDial" style="--angle:${s.grid_angle_deg}deg" aria-hidden="true">${Math.round(s.grid_angle_deg)}°</div>
            </div>
          </div>
          <div class="controlCard" data-card="speed">
            <div class="ctrlLabel">How fast should it fly?</div>
            <div class="ctrlValue">${s.speed_mps.toFixed(1)}<span class="unit">m/s</span></div>
            <div class="ctrlHint">Slower = sharper photos in wind. Faster = shorter flights.</div>
            <input type="range" min="${speedMin}" max="${speedMax}" step="0.1" value="${s.speed_mps}" data-control="speed_mps" />
            <div class="tinyHint">Range ${speedMin.toFixed(1)}-${speedMax.toFixed(1)} m/s${profile?.verified ? " from analyzed folder/profile" : " until profile is verified"}.</div>
          </div>
          <div class="controlCard" data-card="gimbal">
            <div class="ctrlLabel">Camera angle</div>
            <div class="ctrlValue">${s.gimbal_pitch_deg.toFixed(0)}<span class="unit">°</span></div>
            <div class="ctrlHint">−90° looks straight down. −45° for oblique scans.</div>
            <input type="range" min="${gimbalMin}" max="${gimbalMax}" step="1" value="${s.gimbal_pitch_deg}" data-control="gimbal_pitch_deg" />
            <div class="ctrlChips">
              <button class="miniChip ${s.gimbal_pitch_deg === -90 ? "active" : ""}" data-set="gimbal_pitch_deg:-90">Nadir</button>
              <button class="miniChip ${s.gimbal_pitch_deg === -65 ? "active" : ""}" data-set="gimbal_pitch_deg:-65">Oblique</button>
              <button class="miniChip ${s.gimbal_pitch_deg === -45 ? "active" : ""}" data-set="gimbal_pitch_deg:-45">Inspection</button>
            </div>
          </div>
          <div class="controlCard obstacleCard" data-card="obstacle">
            <div class="ctrlLabel">Obstacle avoidance</div>
            <div class="ctrlValue">${s.obstacle_avoidance_mode === "bypass" ? "Bypass" : s.obstacle_avoidance_mode === "brake" ? "Brake" : "Off"}</div>
            <div class="ctrlHint">This planner may not encode DJI Fly obstacle settings into KMZ. Verify behavior in DJI Fly before starting the mission.</div>
            <div class="obstacleOptions">
              <button class="optionTile ${s.obstacle_avoidance_mode === "bypass" ? "active" : ""}" data-issue-action="set-obstacle-bypass" data-card-id="obstacle">
                <strong>Bypass obstacles if DJI Fly supports it</strong>
                <span>Preferred when DJI Fly offers bypass for the aircraft, lighting, and route.</span>
              </button>
              <button class="optionTile ${s.obstacle_avoidance_mode === "brake" ? "active" : ""}" data-issue-action="set-obstacle-brake" data-card-id="obstacle">
                <strong>Brake when obstacle is detected</strong>
                <span>Stops instead of planning around objects. Verify the route can be recovered safely.</span>
              </button>
              <button class="optionTile danger ${s.obstacle_avoidance_mode === "off" ? "active" : ""}" data-issue-action="set-obstacle-off" data-card-id="obstacle">
                <strong>Off — no obstacle avoidance</strong>
                <span>Not recommended unless the pilot deliberately accepts the condition.</span>
              </button>
            </div>
            <div class="tinyHint">${escape(obstacleEvidence)}</div>
            <div class="tinyHint">Mini 5 Pro notes: official DJI material describes omnidirectional obstacle sensing/APAS support, but sensing depends on conditions and does not replace VLOS or manual clearance checks.</div>
            <div class="vActions">
              <button class="vBtn ${s.obstacle_avoidance_confirmed ? "" : "primary"}" data-issue-action="ack-obstacle" data-card-id="obstacle">${s.obstacle_avoidance_confirmed ? "Checked in DJI Fly" : "Mark checked in DJI Fly"}</button>
              <button class="vBtn" data-issue-action="wizard:obstacle-avoidance" data-card-id="obstacle-avoidance-unverified">Show tutorial</button>
            </div>
            ${this.openWizards.has("obstacle-avoidance-unverified") ? `
              <div class="wizardPanel">
                <ol>
                  <li>Open the generated or placeholder mission in DJI Fly before takeoff.</li>
                  <li>Open safety/obstacle settings and check which modes DJI Fly actually offers for this aircraft and firmware.</li>
                  <li>Select Bypass or Brake when appropriate; use Off only after a deliberate pilot decision.</li>
                  <li>Confirm visual line of sight, manual clearance, emergency pause, and RTH before starting.</li>
                </ol>
                <button class="wizardClose" data-close-wizard="obstacle-avoidance-unverified">Hide steps</button>
              </div>
            ` : ""}
          </div>
          ${isStandardOrExpert ? `
          <div class="controlCard" data-card="rth">
            <div class="ctrlLabel">Return-to-Home altitude</div>
            <div class="ctrlValue">${s.rth_height_m.toFixed(0)}<span class="unit">m</span></div>
            <div class="ctrlHint">Should clear all obstacles between you and the route.</div>
            <input type="range" min="30" max="120" step="1" value="${s.rth_height_m}" data-control="rth_height_m" />
          </div>` : ""}
          ${isExpert ? `
          <div class="controlCard" data-card="wind">
            <div class="ctrlLabel">Wind risk</div>
            <div class="ctrlValue">${s.wind_risk}</div>
            <div class="ctrlHint">Used in validation hints. Verify with your weather source.</div>
            <div class="ctrlChips">
              <button class="miniChip ${s.wind_risk === "low" ? "active" : ""}" data-set="wind_risk:low">Low</button>
              <button class="miniChip ${s.wind_risk === "moderate" ? "active" : ""}" data-set="wind_risk:moderate">Moderate</button>
              <button class="miniChip ${s.wind_risk === "high" ? "active" : ""}" data-set="wind_risk:high">High</button>
            </div>
          </div>` : ""}
        </div>
      </section>
    `;
  }

  private warningsSection(): string {
    const cards = humanize(this.host.validation());
    const groups = categorize(cards);
    const progress = readinessProgress(cards);
    const showReady = this.host.state.uiMode !== "beginner";
    const blocking = cards.filter((c) => c.category === "action").length;
    const review = cards.filter((c) => c.category === "review").length;
    const unresolved = cards.filter((c) => c.category === "review" && !c.reviewed);
    return `
      <section class="cardSection" id="validationSection">
        <h3>Readiness <span class="count">${progress.resolved} of ${progress.total} ready/reviewed</span></h3>
        <div class="readinessCompact">
          <div class="${blocking ? "bad" : "good"}"><strong>${blocking ? "Mission file not valid" : "Mission file valid"}</strong><span>${blocking ? `${blocking} blocking error${blocking === 1 ? "" : "s"}` : "No structural blockers detected"}</span></div>
          <div class="${unresolved.length ? "warn" : "good"}"><strong>${review} item${review === 1 ? "" : "s"} need pilot review</strong><span>${unresolved.length ? "Export available after acknowledgement" : "Pilot review complete"}</span></div>
        </div>
        ${unresolved.length ? this.reviewFlow(unresolved[0], unresolved.length) : ""}
        ${groups.filter((g) => g.key !== "ready" || showReady).map((g) => this.warningGroup(g)).join("")}
      </section>
    `;
  }

  private reviewFlow(card: FriendlyWarning, remaining: number): string {
    const primary = card.actions.find((action) => action.primary) ?? card.actions[0];
    const ackId = card.raw?.acknowledgement_id ?? card.id;
    return `
      <div class="reviewFlow">
        <div class="reviewFlowHead">
          <span>Pilot review ${remaining} remaining</span>
          <strong>${escape(card.title)}</strong>
        </div>
        <p>${escape(card.detail || card.raw?.message || "")}</p>
        <p><strong>Consequence:</strong> ${escape(card.why || card.raw?.consequence || "Review this item before flight.")}</p>
        <div class="vActions">
          ${primary ? `<button class="vBtn primary" data-issue-action="${primary.action}" data-card-id="${card.id}">Fix now</button>` : ""}
          <button class="vBtn" data-issue-action="mark-reviewed:${ackId}" data-card-id="${card.id}">Mark reviewed</button>
          <button class="vBtn" data-issue-action="accept-risk:${ackId}" data-card-id="${card.id}">Accept risk and continue</button>
          ${card.wizard ? `<button class="vBtn" data-issue-action="wizard:${card.id}" data-card-id="${card.id}">Show tutorial</button>` : ""}
        </div>
      </div>
    `;
  }

  private warningGroup(group: WarningCategory): string {
    if (!group.cards.length) {
      return `
        <div class="warningCategory" data-empty="true">
          <h3 style="text-transform:none;font-size:12px;color:var(--muted);font-weight:600;letter-spacing:0;margin:8px 0 4px;">${group.title} · ${group.caption}</h3>
          <div class="vCard placeholder good">
            <div class="vIcon">✓</div>
            <div class="vBody"><div class="vTitle">Nothing here</div><div class="vDetail">Looks clean.</div></div>
          </div>
        </div>`;
    }
    return `
      <div class="warningCategory">
        <h3 style="text-transform:none;font-size:12px;color:var(--muted);font-weight:600;letter-spacing:0;margin:8px 0 4px;">${group.title} · ${group.caption}</h3>
        ${group.cards.map((c) => this.warningCard(c)).join("")}
      </div>`;
  }

  private warningCard(c: FriendlyWarning): string {
    const severityIcon = c.severity === "good" ? "✓" : c.severity === "warn" ? "!" : "✕";
    const wizardOpen = this.openWizards.has(c.id);
    return `
      <div class="vCard ${c.severity}">
        <div class="vIcon">${severityIcon}</div>
        <div class="vBody">
          <div class="vTitle">${escape(c.title)}</div>
          ${c.detail ? `<div class="vDetail">${escape(c.detail)}</div>` : ""}
          ${c.actions.length ? `
            <div class="vActions">
              ${c.actions.map((a) => `<button class="vBtn ${a.primary ? "primary" : ""}" data-issue-action="${a.action}" data-card-id="${c.id}">${escape(a.label)}</button>`).join("")}
            </div>
          ` : ""}
          ${wizardOpen && c.wizard ? `
            <div class="wizardPanel">
              <ol>${c.wizard.map((s) => `<li>${escape(s.text)}${s.detail ? `<br/><code>${escape(s.detail)}</code>` : ""}</li>`).join("")}</ol>
              <button class="wizardClose" data-close-wizard="${c.id}">Hide steps</button>
            </div>
          ` : ""}
        </div>
      </div>
    `;
  }

  private exportSection(): string {
    const report = this.host.validation();
    const list = exportChecklist(this.host.state, this.host.hasGeometry(), this.host.hasGrid(), report);
    const ready = this.host.exportReady();
    const camera = this.host.state.profile?.camera ?? this.host.state.camera;
    const strategy = photoActionStrategyForMission(this.host.mission(), this.host.state, camera);
    const segmented = strategy.key === "segmented_wpml_stop_and_shoot";
    const blocking = report.issues.filter((issue) => (issue.category ?? (issue.severity === "error" ? "blocking" : "pilot_review")) === "blocking").length;
    const unresolved = report.issues.filter((issue) => issue.category === "pilot_review" && !issue.reviewed).length;
    const buttonLabel = ready
      ? segmented
        ? `Export ${strategy.segmentCount ?? 1} DJI Fly mission files`
        : "Export KMZ with advisory report"
      : "Generate flight path first";
    return `
      <section class="cardSection" id="exportSection">
        <h3>Export</h3>
        <div class="exportRow">
          <div class="checklistCard">
            <h4>Before exporting</h4>
            <ul>
              ${list.map((i) => `<li class="${i.done ? "done" : ""}"><span class="checkmark">${i.done ? "✓" : ""}</span><span>${escape(i.label)}</span></li>`).join("")}
            </ul>
          </div>
          <div class="exportActions">
            <button id="importPlaceholderBtn" class="chipBtn">${this.host.state.waypointReport ? "Analyze waypoint folder again" : "Analyze DJI waypoint folder"}</button>
            <button id="simulateBtnSheet" class="chipBtn">Simulate flight</button>
            <div class="packageChoices" role="radiogroup" aria-label="Export package">
              <button class="miniChip ${this.host.state.exportPackage === "kmz" ? "active" : ""}" data-export-package="kmz">Download KMZ only</button>
              <button class="miniChip ${this.host.state.exportPackage === "instructions" ? "active" : ""}" data-export-package="instructions">KMZ + instructions HTML</button>
              <button class="miniChip ${this.host.state.exportPackage === "audit" ? "active" : ""}" data-export-package="audit">Full audit package</button>
            </div>
            ${segmented ? `<p class="tinyHint strongHint">This plan exceeds one DJI Fly mission. Export always downloads a ZIP with numbered KMZ files, instructions, hashes, and a segment manifest. Fly the parts in order; process all photos together.</p>` : ""}
            <div class="pilotAuthority ${this.host.state.pilotAuthorityConfirmed ? "done" : ""}">
              <strong>Pilot authority / final responsibility</strong>
              <p>I understand this software assists planning only. The pilot must check airspace, weather, visibility, obstacles, terrain clearance, local regulations, battery margin, RTH, and DJI Fly behavior before flight.</p>
              <button class="vBtn ${this.host.state.pilotAuthorityConfirmed ? "" : "primary"}" data-issue-action="confirm-pilot-authority" data-card-id="pilot-authority-missing">${this.host.state.pilotAuthorityConfirmed ? "Confirmed" : "Confirm before export"}</button>
            </div>
            <button id="exportBtnSheet" class="primaryCta compact ${ready ? "success" : "muted"}" ${ready ? "" : "disabled"}>${buttonLabel}</button>
          </div>
        </div>
        <p class="tinyHint">Export downloads a bundle locally. Validation findings remain in the report as advice; the pilot decides whether to use the mission.</p>
        ${this.installIntoDjiFlySection()}
        ${this.loadMissionTutorial()}
      </section>
    `;
  }

  private installIntoDjiFlySection(): string {
    const tool = this.host.state.installTool;
    const segmented = this.host.mission().settings.photo_action_strategy === "segmented_wpml_stop_and_shoot";
    const camera = this.host.state.profile?.camera ?? this.host.state.camera;
    const segmentCount = photoActionStrategyForMission(this.host.mission(), this.host.state, camera).segmentCount ?? 1;
    const scan = tool.scanReport;
    const dry = tool.dryRunReport;
    const installed = tool.lastInstallReport;
    const roots = Array.isArray(scan?.roots) ? scan.roots : dry?.root ? [dry.root] : [];
    const activeRoot = roots.find((root: any) => root.path === tool.waypointRoot) ?? roots[0] ?? null;
    const missions = Array.isArray(activeRoot?.missions) ? activeRoot.missions : [];
    const selected = tool.selectedPlaceholder || (
      segmented ? activeRoot?.selected_companion_template?.folder_name : activeRoot?.selected_placeholder?.folder_name
    ) || "";
    const expiresAt = typeof dry?.expires_at === "string" ? Date.parse(dry.expires_at) : Number.NaN;
    const previewReady = Boolean(dry?.ok && dry?.plan_id && Number.isFinite(expiresAt) && expiresAt > Date.now());
    const rollbackSupported = dry?.rollback_supported === true;
    const canPrepareImport = this.host.mission().waypoints.length >= 2;
    const report = installed ?? dry ?? scan;
    const states = report?.states ?? {
      device_not_found: !activeRoot,
      waypoint_folder_found: Boolean(activeRoot),
      placeholder_selected: Boolean(selected),
      backup_created: false,
      mission_installed: false,
      verification_passed: false,
      manual_check_required: true
    };
    const stateRows = [
      ["device_not_found", "Device not found", states.device_not_found ? "needs attention" : "ok"],
      ["waypoint_folder_found", "Waypoint folder found", states.waypoint_folder_found ? "ok" : "missing"],
      ["placeholder_selected", segmented ? "Mission folder structure ready" : "Placeholder selected", states.placeholder_selected ? "ok" : "missing"],
      ["backup_created", segmented ? "Rollback receipt created" : "Backup created", states.backup_created ? "ok" : "pending"],
      ["mission_installed", "Mission installed", states.mission_installed ? "ok" : "pending"],
      ["verification_passed", "Verification passed", states.verification_passed ? "ok" : "pending"],
      ["manual_check_required", "Manual check required", states.manual_check_required ? "required" : "ok"]
    ] as const;
    const actions = Array.isArray(dry?.actions) ? dry.actions : Array.isArray(installed?.actions) ? installed.actions : [];
    const verification = installed?.verification ?? null;
    return `
      <div class="installTool" id="djiFlyInstallTool">
        <div class="installToolHead">
          <div>
            <h4>${segmented ? "Add the complete mission set to DJI Fly" : "Install generated mission into DJI Fly"}</h4>
            <p>${segmented
              ? "DroneStrata discovers the Android waypoint folder, reuses clean observed companion records when available (or creates the minimal mission structure), and verifies every fresh numbered KMZ."
              : "Transactional folder install: preview exact changes, back up when the connection supports it, preserve companion files, and verify the result."}</p>
          </div>
          <span class="installBadge">${verification?.ok ? "Verified" : previewReady ? "Preview ready" : dry?.ok ? "Preview expired" : activeRoot ? "Folder found" : "Not connected"}</span>
        </div>
        <label class="pathInputLabel">
          <span>DJI Fly waypoint folder path visible to this server</span>
          <input id="installRootInput" value="${escape(tool.waypointRoot)}" placeholder="/mnt/c/Users/.../waypoint or /media/$USER/RC2/.../waypoint" />
        </label>
        <div class="installActions">
          <button class="chipBtn" id="browseInstallRootBtn">Browse server path</button>
          <button class="chipBtn" id="scanInstallBtn">Detect storage</button>
          <button class="chipBtn" id="dryRunInstallBtn" ${canPrepareImport ? "" : "disabled"}>Prepare automatic import</button>
          <button class="primaryCta compact success" id="applyInstallBtn" ${this.host.exportReady() && states.placeholder_selected && previewReady ? "" : "disabled"}>${segmented ? `Add ${segmentCount} verified missions` : "Apply verified plan"}</button>
        </div>
        ${previewReady && !rollbackSupported ? `<p class="tinyHint strongHint warnText">This connection can verify the phone write but cannot create a restorable backup. Reconnect through a mounted filesystem to require rollback.</p>` : ""}
        <details class="installDetails remoteAccessHelp">
          <summary>Phone is connected to Windows while DroneStrata runs in WSL</summary>
          <p>If Windows exposes the waypoint folder through a normal drive or copied folder, browse to it from WSL as <code>/mnt/c/...</code> and select <code>Android/data/dji.go.v5/files/waypoint</code>.</p>
          <p>If Windows shows the phone only as <code>This PC\\Operator's phone\\Internal storage</code> or another Portable Device/MTP location, paste that path directly. DroneStrata will use the Windows MTP bridge when available: copy the phone waypoint folder into a staging path, run dry-run/apply there, copy changed mission files back to the phone, and verify the phone copy.</p>
          <p>Browser folder upload is useful for profile analysis, but it is a copied upload on the server; it is not the live phone folder for one-click install.</p>
        </details>
        ${segmented ? `<p class="tinyHint strongHint">The aggregate plan may exceed 200 photos; each generated DJI mission remains within the verified per-file waypoint limit. Boundary overlap preserves route continuity between numbered parts.</p>` : ""}
        ${missions.length ? `
          <label class="pathInputLabel">
            <span>${segmented ? "Companion-file template (left untouched)" : "Placeholder mission"}</span>
            <select id="installPlaceholderSelect">
              ${missions.map((mission: any) => `
                <option value="${escape(mission.folder_name)}" ${selected === mission.folder_name ? "selected" : ""}>
                  ${escape(mission.folder_name)} · ${Number(mission.kmz?.waypoint_count ?? 0)} wp · ${Number(mission.kmz?.take_photo_count ?? 0)} photo actions
                </option>
              `).join("")}
            </select>
          </label>
        ` : ""}
        <div class="installStateGrid">
          ${stateRows.map(([key, label, status]) => `
            <div class="installState ${status}" data-install-state="${key}">
              <span>${status === "ok" ? "✓" : status === "missing" || status === "needs attention" ? "!" : "…"}</span>
              <strong>${label}</strong>
            </div>
          `).join("")}
        </div>
        ${Array.isArray(report?.plain_language) ? `<div class="reportPlain compact">${report.plain_language.map((line: string) => `<p>${escape(line)}</p>`).join("")}</div>` : ""}
        ${Array.isArray(report?.errors) && report.errors.length ? `<div class="tinyHint warnText">${report.errors.map((line: string) => escape(line)).join(" ")}</div>` : ""}
        ${Array.isArray(report?.warnings) && report.warnings.length ? `<div class="tinyHint">${report.warnings.map((line: string) => escape(line)).join(" ")}</div>` : ""}
        ${actions.length ? `
          <details class="installDetails" ${this.host.state.uiMode === "expert" ? "open" : ""}>
            <summary>Dry-run actions</summary>
            <ul>${actions.map((action: any) => `<li><strong>${escape(String(action.op))}</strong> ${escape(String(action.target ?? action.source ?? ""))}</li>`).join("")}</ul>
          </details>
        ` : ""}
        ${verification ? `
          <div class="verificationGrid">
            ${Object.entries(verification.checks ?? {}).map(([key, value]) => `
              <div class="${value ? "done" : "bad"}"><span>${value ? "✓" : "!"}</span>${escape(key.replaceAll("_", " "))}</div>
            `).join("")}
          </div>
        ` : ""}
        <p class="tinyHint">The installer never edits global DJI capability JSON files. After install, still open DJI Fly and check route, altitude, speed, gimbal, storage, obstacle avoidance, and every Take Photo action before flight.</p>
      </div>
    `;
  }

  private loadMissionTutorial(): string {
    const segmented = this.host.mission().settings.photo_action_strategy === "segmented_wpml_stop_and_shoot";
    const camera = this.host.state.profile?.camera ?? this.host.state.camera;
    const segmentCount = photoActionStrategyForMission(this.host.mission(), this.host.state, camera).segmentCount ?? 1;
    const checklist = segmented ? [
      "Connect and unlock the Android device in file-transfer mode.",
      "Use Prepare automatic import; DroneStrata discovers the DJI Fly waypoint folder.",
      `Review the ${segmentCount} fresh mission IDs and apply the verified plan.`,
      "Reopen DJI Fly and confirm every numbered mission part appears.",
      "Fly the parts in numeric order and keep the overlap photos.",
      "Check camera storage, free space, altitude, speed, gimbal, RTH, battery, and route.",
      "Keep manual abort available for the first operational run."
    ] : [
      "Create and save a small temporary waypoint mission in DJI Fly.",
      "Find Android/data/dji.go.v5/files/waypoint or use a zip/copy workflow if scoped storage hides it.",
      "Back up the original placeholder KMZ before replacing anything.",
      "Rename the generated KMZ to match the placeholder KMZ filename when using replacement workflow.",
      "Reopen DJI Fly, load the saved waypoint mission, and verify the preview updates.",
      "If using interval capture, set DJI Fly interval shooting to the planned interval and start it before the waypoint mission.",
      "Check camera storage target and free space.",
      "Check altitude, speed, gimbal, camera capture, obstacle avoidance, RTH, battery, and route.",
      "Plan the first operational run with conservative altitude, speed, battery margin, and manual abort available."
    ];
    return `
      <details class="loadTutorial">
        <summary>How to load this mission in DJI Fly</summary>
        <div class="tutorialTabs">
          <button class="miniChip active" data-tutorial-tab="usb">DJI RC 2 via USB</button>
          <button class="miniChip" data-tutorial-tab="microsd">microSD/file manager</button>
          <button class="miniChip" data-tutorial-tab="phone">phone/tablet DJI Fly</button>
        </div>
        <div class="tutorialPanel" data-tutorial-panel="usb">
          <div class="diagramBox">${segmented ? "Android device connected by USB; DroneStrata discovers the waypoint folder and adds fresh numbered mission entries." : "Illustration placeholder: controller connected by USB, waypoint folder open, placeholder KMZ backed up."}</div>
          ${this.host.state.settings.capture_method === "interval" ? `<p class="tinyHint"><strong>Photo capture note:</strong> this KMZ does not press the shutter. Set DJI Fly interval shooting to ${this.host.state.settings.photo_interval_sec.toFixed(1)} s, confirm storage/free space, start interval shooting, then start the waypoint mission.</p>` : ""}
          ${segmented ? `<ol>
            <li>Connect and unlock the Android device in file-transfer mode.</li>
            <li>Click <strong>Prepare automatic import</strong>; no folder path is needed when the device is discoverable.</li>
            <li>Review the fresh mission IDs, then click <strong>Add ${segmentCount} verified missions</strong>.</li>
            <li>Reopen DJI Fly and inspect every numbered part before flight.</li>
          </ol>` : `<ol>
            <li>Connect DJI RC 2 or the copied controller storage to this computer.</li>
            <li>Navigate to <code>Android/data/dji.go.v5/files/waypoint</code>.</li>
            <li>Find the newest random-ID mission folder and back up its KMZ.</li>
            <li>Rename the generated KMZ to the placeholder KMZ filename, then replace only that KMZ.</li>
            <li>Reopen DJI Fly and load the saved waypoint mission so the preview updates.</li>
          </ol>`}
        </div>
        <div class="tutorialPanel" data-tutorial-panel="microsd" hidden>
          <div class="diagramBox">Illustration placeholder: file manager copying a zipped waypoint directory and KMZ backup.</div>
          <ol>
            <li>Use the controller file manager to copy or zip the waypoint directory.</li>
            <li>Move the zip/KMZ through microSD or USB storage.</li>
            <li>Never edit capability JSON files directly.</li>
            <li>If DJI Fly shows the old preview, close DJI Fly, reopen it, and open the saved mission again.</li>
          </ol>
        </div>
        <div class="tutorialPanel" data-tutorial-panel="phone" hidden>
          <div class="diagramBox">Illustration placeholder: phone/tablet DJI Fly storage and share/copy workflow.</div>
          <ol>
            <li>Create the placeholder mission in DJI Fly on the phone/tablet you will fly with.</li>
            <li>Copy or zip <code>Android/data/dji.go.v5/files/waypoint</code> if the folder is visible.</li>
            <li>If Android scoped storage hides the folder, use USB file transfer, DJI Fly export/share options if available, or a file manager with access.</li>
          </ol>
        </div>
        <div class="installChecklist">
          ${checklist.map((item, index) => `<label><input type="checkbox" data-load-check="${index}" /> <span>${escape(item)}</span></label>`).join("")}
        </div>
        <p class="tinyHint">Recovery: if the waypoint folder is not visible, keep the device unlocked in file-transfer mode, or mount/copy the folder through USB. ${segmented ? "A filesystem import has a content-bound rollback receipt; Windows MTP is verified after copy but cannot promise atomic rollback." : "If DJI Fly still shows the old preview, open the saved mission again after replacing the KMZ."}</p>
      </details>
    `;
  }

  private advancedSection(): string {
    if (this.host.state.uiMode === "beginner") return "";
    const profile = this.host.state.profile;
    const placeholder = this.host.state.placeholder;
    const report = this.host.state.waypointReport;
    const showRaw = this.host.state.uiMode === "expert";
    return `
      <section class="cardSection">
        <h3>Advanced</h3>
        <div class="expertGrid">
          <div class="expertCard">
            <h4>Drone profile</h4>
            <div><strong>${escape(profile?.aircraft_name ?? "No backend profile")}</strong> · ${escape(profile?.profile_name ?? "")}</div>
            <div class="tinyHint">Verified from local DJI Fly files: ${profile?.verified ? "yes" : "no"}</div>
            <div class="tinyHint">Verified sample hashes: ${profile?.verified_sample_hashes?.length ?? 0}</div>
          </div>
          <div class="expertCard">
            <h4>Placeholder</h4>
            <div>${escape(placeholder?.filename ?? "Not imported")}</div>
            <div class="tinyHint">SHA-256: <code>${escape((placeholder?.sha256 ?? "—").slice(0, 24))}…</code></div>
            ${placeholder ? `<div class="classificationBadges">${Object.entries(placeholder.classification).slice(0, 14).map(([k, v]) => `<span><code>${escape(k)}</code> · ${escape(String(v))}</span>`).join("")}</div>` : ""}
          </div>
          <div class="expertCard">
            <h4>Waypoint directory</h4>
            <div>${report ? `${report.summary.saved_mission_count} missions · ${report.summary.capability_file_count} capability files` : "Not analyzed"}</div>
            <div class="tinyHint">Compatibility score: ${report?.compatibility.score ?? 0}/100</div>
            ${report ? `<div class="classificationBadges">${Object.entries(report.field_catalog).slice(0, 14).map(([k, v]) => `<span><code>${escape(k)}</code> · ${escape(String(v.status))}</span>`).join("")}</div>` : ""}
          </div>
          ${showRaw ? `
            <div class="expertCard">
              <h4>WPML preview (first 6 waypoints)</h4>
              <code>${escape(this.wpmlPreview(6))}</code>
            </div>
            <div class="expertCard">
              <h4>Export manifest preview</h4>
              <code>${escape(JSON.stringify(this.manifestPreview(), null, 2))}</code>
            </div>` : ""}
        </div>
        ${showRaw ? `
          <section class="cardSection">
            <h3>Raw mission table</h3>
            <div style="max-height:240px;overflow:auto;border:1px solid var(--line);border-radius:var(--radius-md);">
              <table class="rawTable">
                <thead><tr><th>#</th><th>Lat</th><th>Lon</th><th>Alt m</th><th>Speed m/s</th><th>Gimbal °</th></tr></thead>
                <tbody>${this.host.mission().waypoints.map((wp, i) => `
                  <tr><td>${i + 1}</td><td>${wp.point.lat.toFixed(7)}</td><td>${wp.point.lon.toFixed(7)}</td><td>${wp.altitude_m.toFixed(1)}</td><td>${wp.speed_mps.toFixed(1)}</td><td>${wp.gimbal_pitch_deg.toFixed(0)}</td></tr>
                `).join("")}</tbody>
              </table>
            </div>
            <div class="tinyHint">Raw fields are exposed only because Expert mode is on.</div>
          </section>` : ""}
      </section>
    `;
  }

  private wpmlPreview(count: number): string {
    const wps = this.host.mission().waypoints.slice(0, count);
    const parts = wps.map((wp, i) => `  <Placemark>\n    <name>WP${i + 1}</name>\n    <wpml:executeHeight>${wp.altitude_m.toFixed(1)}</wpml:executeHeight>\n    <wpml:waypointSpeed>${wp.speed_mps.toFixed(1)}</wpml:waypointSpeed>\n    <Point><coordinates>${wp.point.lon.toFixed(7)},${wp.point.lat.toFixed(7)}</coordinates></Point>\n  </Placemark>`).join("\n");
    return `<wpml:Document>\n${parts}\n</wpml:Document>`;
  }

  private manifestPreview(): object {
    const m = this.host.mission();
    return {
      waypoints: m.waypoints.length,
      distance_m: Math.round(m.stats?.estimated_distance_m ?? 0),
      estimated_image_count: m.stats?.estimated_image_count ?? 0,
      profile_verified: Boolean(this.host.state.profile?.verified),
      placeholder_sha256_prefix: this.host.state.placeholder?.sha256?.slice(0, 8) ?? null,
      grid_angle_deg: this.host.state.settings.grid_angle_deg
    };
  }

  private bindBody(): void {
    document.getElementById("expandSheetBtn")?.addEventListener("click", () => this.setMode("half"));

    document.querySelectorAll<HTMLInputElement>("input[data-control]").forEach((input) => {
      input.addEventListener("input", () => {
        const key = input.dataset.control!;
        const value = Number(input.value);
        if (key === "frontal_overlap_pct") this.host.setSetting("frontal_overlap", value / 100);
        else if (key === "side_overlap_pct") this.host.setSetting("side_overlap", value / 100);
        else this.host.setSetting(key, value);
        if (key === "altitude_m") this.host.applyAltitude();
      });
    });

    document.querySelectorAll<HTMLButtonElement>("[data-set]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const [key, raw] = btn.dataset.set!.split(":");
        const value = Number.isFinite(Number(raw)) ? Number(raw) : raw;
        this.host.setSetting(key, value);
        if (key === "altitude_m") this.host.applyAltitude();
      });
    });

    document.querySelectorAll<HTMLButtonElement>("[data-issue-action]").forEach((btn) => {
      const action = btn.dataset.issueAction!;
      const cardId = btn.dataset.cardId!;
      if (action.startsWith("wizard:")) {
        btn.addEventListener("click", () => this.toggleWizard(cardId));
        return;
      }
      if (action.startsWith("why:")) {
        btn.addEventListener("click", () => this.host.resolveAction(action));
        return;
      }
      if (!isKnownAction(action)) return;
      btn.addEventListener("click", () => this.host.resolveAction(action));
    });
    document.querySelectorAll<HTMLButtonElement>("[data-close-wizard]").forEach((btn) => {
      btn.addEventListener("click", () => this.toggleWizard(btn.dataset.closeWizard!));
    });

    document.getElementById("importPlaceholderBtn")?.addEventListener("click", () => this.host.importPlaceholder());
    document.getElementById("simulateBtnSheet")?.addEventListener("click", () => this.host.simulate());
    document.getElementById("optimizeAcquisitionBtn")?.addEventListener("click", () => this.host.optimizeAcquisition?.());
    document.getElementById("downloadAcquisitionManifestBtn")?.addEventListener("click", () => this.host.downloadAcquisitionManifest?.());
    document.getElementById("discardAcquisitionPlanBtn")?.addEventListener("click", () => this.host.discardAcquisitionPlan?.());
    document.getElementById("exportBtnSheet")?.addEventListener("click", () => this.host.exportKmz());
    document.getElementById("capabilityProbeBtn")?.addEventListener("click", () => this.host.exportCapabilityProbe());
    document.getElementById("browseInstallRootBtn")?.addEventListener("click", () => this.host.browseInstallRoot());
    document.getElementById("scanInstallBtn")?.addEventListener("click", () => this.host.scanDjiFlyInstall());
    document.getElementById("dryRunInstallBtn")?.addEventListener("click", () => this.host.dryRunDjiFlyInstall());
    document.getElementById("applyInstallBtn")?.addEventListener("click", () => this.host.applyDjiFlyInstall());
    document.getElementById("installRootInput")?.addEventListener("change", (e) => {
      this.host.setInstallRoot((e.target as HTMLInputElement).value);
    });
    document.getElementById("installPlaceholderSelect")?.addEventListener("change", (e) => {
      this.host.setInstallPlaceholder((e.target as HTMLSelectElement).value);
    });
    document.getElementById("reviewRemainingBtn")?.addEventListener("click", () => this.scrollTo("validation"));

    document.querySelectorAll<HTMLButtonElement>("[data-export-package]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.host.state.exportPackage = btn.dataset.exportPackage as typeof this.host.state.exportPackage;
        this.host.saveState();
        this.render();
      });
    });

    document.querySelectorAll<HTMLButtonElement>("[data-tutorial-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.tutorialTab!;
        document.querySelectorAll<HTMLButtonElement>("[data-tutorial-tab]").forEach((item) => item.classList.toggle("active", item === btn));
        document.querySelectorAll<HTMLElement>("[data-tutorial-panel]").forEach((panel) => {
          panel.hidden = panel.dataset.tutorialPanel !== target;
        });
      });
    });

    document.querySelectorAll<HTMLButtonElement>("[data-sheet-snap]").forEach((btn) => {
      btn.addEventListener("click", () => this.setMode(btn.dataset.sheetSnap as SheetMode));
    });
    document.querySelectorAll<HTMLButtonElement>("[data-sheet-pin]").forEach((btn) => {
      btn.addEventListener("click", () => this.setPin(btn.dataset.sheetPin as SheetPin));
    });
    document.getElementById("sheetResetBtn")?.addEventListener("click", () => this.resetPosition());
  }

  private bindHandle(): void {
    const sheet = document.getElementById("sheet")!;
    const handle = document.getElementById("sheetHandle")!;

    handle.addEventListener("keydown", (e: KeyboardEvent) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); this.cycleMode(); }
    });

    handle.addEventListener("pointerdown", (e: PointerEvent) => {
      this.dragging = true;
      this.dragMoved = false;
      const pin = this.effectivePin();
      const rect = sheet.getBoundingClientRect();
      this.dragStartCoord = pin === "bottom" ? e.clientY : e.clientX;
      this.dragStartSize = pin === "bottom" ? rect.height : rect.width;
      handle.setPointerCapture(e.pointerId);
    });

    handle.addEventListener("pointermove", (e: PointerEvent) => {
      if (!this.dragging) return;
      const pin = this.effectivePin();
      const cur = pin === "bottom" ? e.clientY : e.clientX;
      const delta = pin === "bottom"
        ? this.dragStartCoord - cur                  // sheet grows when pulling up
        : pin === "right" ? this.dragStartCoord - cur // sheet grows when pulling left
        : cur - this.dragStartCoord;                 // left-pin: grow when pulling right
      if (Math.abs(delta) > 2) this.dragMoved = true;
      if (pin === "bottom") {
        const newH = clamp(this.dragStartSize + delta, MIN_HEIGHT, window.innerHeight - 80);
        sheet.style.height = `${newH}px`;
        setSheetHeight(newH);
      } else {
        const newW = clamp(this.dragStartSize + delta, MIN_WIDTH, Math.min(720, window.innerWidth - 80));
        sheet.style.width = `${newW}px`;
        setSheetHeight(0);
      }
    });

    const finalize = () => {
      if (!this.dragging) return;
      this.dragging = false;
      const pin = this.effectivePin();
      const rect = sheet.getBoundingClientRect();
      if (!this.dragMoved) {
        // Treat as a click: cycle through presets like a tap on the handle.
        this.cycleMode();
        return;
      }
      // Snap only if released near a preset; otherwise keep custom.
      if (pin === "bottom") {
        const presets = presetHeights();
        const h = rect.height;
        const snapped = pickSnap(h, [presets.collapsed, presets.half, presets.full]);
        if (snapped) {
          this.host.state.sheetCustomHeight = null;
          if (snapped === presets.collapsed) this.host.state.sheetMode = "collapsed";
          else if (snapped === presets.half) this.host.state.sheetMode = "half";
          else this.host.state.sheetMode = "full";
        } else {
          this.host.state.sheetCustomHeight = Math.round(h);
          this.host.state.sheetMode = "custom";
        }
      } else {
        const presets = presetWidths();
        const w = rect.width;
        const snapped = pickSnap(w, [presets.collapsed, presets.half, presets.full]);
        if (snapped) {
          this.host.state.sheetCustomWidth = null;
          if (snapped === presets.collapsed) this.host.state.sheetMode = "collapsed";
          else if (snapped === presets.half) this.host.state.sheetMode = "half";
          else this.host.state.sheetMode = "full";
        } else {
          this.host.state.sheetCustomWidth = Math.round(w);
          this.host.state.sheetMode = "custom";
        }
      }
      this.applyLayout();
      this.refreshSnapChips();
      this.host.saveState();
    };
    handle.addEventListener("pointerup", finalize);
    handle.addEventListener("pointercancel", finalize);
  }
}

function clamp(value: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, value));
}

/** Snap to one of the preset values if within SNAP_THRESHOLD_PX, else null. */
export function pickSnap(value: number, presets: number[]): number | null {
  let best: number | null = null;
  let bestDist = Infinity;
  for (const p of presets) {
    const d = Math.abs(p - value);
    if (d < bestDist) { bestDist = d; best = p; }
  }
  return bestDist <= SNAP_THRESHOLD_PX ? best : null;
}

function fmt(value: number | null | undefined, digits = 1, suffix = ""): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return `${value.toFixed(digits)}${suffix}`;
}

function escape(s: string): string {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" }[c]!));
}

export { Z };
