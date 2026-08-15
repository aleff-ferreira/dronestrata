// @vitest-environment jsdom
import { describe, expect, it, vi } from "vitest";
import { Sheet, isMobileSheetViewport, pickSnap } from "../src/ui/sheet";
import { createDefaultState } from "../src/core/defaults";
import { buildMission } from "../src/core/mission";
import { validateLocal } from "../src/core/validation";

describe("Sheet snap behaviour", () => {
  // pickSnap encodes the guarantee: the sheet does NOT snap unless the
  // released height is within ~24px of a preset.
  const presets = [168, 520, 800];

  it("snaps to the closest preset when within threshold", () => {
    expect(pickSnap(170, presets)).toBe(168);
    expect(pickSnap(516, presets)).toBe(520);
    expect(pickSnap(795, presets)).toBe(800);
  });

  it("returns null when the dragged height is far from every preset", () => {
    expect(pickSnap(300, presets)).toBeNull();
    expect(pickSnap(420, presets)).toBeNull();
    expect(pickSnap(640, presets)).toBeNull();
  });

  it("uses 24px as the snap threshold", () => {
    expect(pickSnap(168 + 24, presets)).toBe(168);
    expect(pickSnap(168 + 25, presets)).toBeNull();
  });

  it("never snaps to an empty preset list", () => {
    expect(pickSnap(300, [])).toBeNull();
  });
});

describe("Sheet mobile layout", () => {
  it("keeps the draggable mission sheet bottom-pinned on mobile", () => {
    document.body.innerHTML = `
      <section id="sheet" data-mode="half">
        <div id="sheetHandle"></div>
        <span id="readinessPill"></span>
        <span id="readinessText"></span>
        <span id="missionTitle"></span>
        <div id="sheetBody"></div>
      </section>
    `;
    Object.defineProperty(window, "innerWidth", { configurable: true, value: 390 });
    Object.defineProperty(window, "innerHeight", { configurable: true, value: 900 });
    const state = createDefaultState();
    state.sheetMode = "half";
    state.sheetPin = "right";
    const host = {
      state,
      mission: () => buildMission(state),
      validation: () => validateLocal(buildMission(state), state),
      exportReady: () => true,
      hasGeometry: () => false,
      hasGrid: () => false,
      setSetting: vi.fn(),
      resolveAction: vi.fn(),
      importPlaceholder: vi.fn(),
      exportKmz: vi.fn(),
      exportCapabilityProbe: vi.fn(),
      browseInstallRoot: vi.fn(),
      scanDjiFlyInstall: vi.fn(),
      dryRunDjiFlyInstall: vi.fn(),
      applyDjiFlyInstall: vi.fn(),
      setInstallRoot: vi.fn(),
      setInstallPlaceholder: vi.fn(),
      simulate: vi.fn(),
      applyAltitude: vi.fn(),
      saveState: vi.fn()
    };

    const sheet = new Sheet(host);
    sheet.render();
    sheet.setPin("right");

    expect(isMobileSheetViewport()).toBe(true);
    expect(state.sheetPin).toBe("bottom");
    expect(document.getElementById("sheet")!.dataset.pin).toBe("bottom");
    expect(document.getElementById("sheet")!.style.height).not.toBe("");
  });
});

describe("Sheet capture workflow", () => {
  it("renders Take photos for orthomosaic as a first-class control", () => {
    document.body.innerHTML = `
      <section id="sheet" data-mode="half">
        <div id="sheetHandle"></div>
        <span id="readinessPill"></span>
        <span id="readinessText"></span>
        <span id="missionTitle"></span>
        <div id="sheetBody"></div>
      </section>
    `;
    const state = createDefaultState();
    state.sheetMode = "half";
    const host = {
      state,
      mission: () => buildMission(state),
      validation: () => validateLocal(buildMission(state), state),
      exportReady: () => true,
      hasGeometry: () => false,
      hasGrid: () => false,
      setSetting: vi.fn(),
      resolveAction: vi.fn(),
      importPlaceholder: vi.fn(),
      exportKmz: vi.fn(),
      exportCapabilityProbe: vi.fn(),
      browseInstallRoot: vi.fn(),
      scanDjiFlyInstall: vi.fn(),
      dryRunDjiFlyInstall: vi.fn(),
      applyDjiFlyInstall: vi.fn(),
      setInstallRoot: vi.fn(),
      setInstallPlaceholder: vi.fn(),
      simulate: vi.fn(),
      applyAltitude: vi.fn(),
      saveState: vi.fn()
    };
    const sheet = new Sheet(host);
    sheet.render();
    expect(document.getElementById("sheetBody")!.textContent).toContain("Take photos for orthomosaic");
    expect(document.getElementById("sheetBody")!.textContent).toContain("Orthophotos require systematic overlapping photos");
    expect(document.getElementById("sheetBody")!.textContent).toContain("Evidence-driven acquisition");
    expect(document.getElementById("sheetBody")!.textContent).toContain("Optimize acquisition");
  });

  it("renders obstacle avoidance, acknowledgement export, and DJI Fly loading tutorial", () => {
    document.body.innerHTML = `
      <section id="sheet" data-mode="half">
        <div id="sheetHandle"></div>
        <span id="readinessPill"></span>
        <span id="readinessText"></span>
        <span id="missionTitle"></span>
        <div id="sheetBody"></div>
      </section>
    `;
    const state = createDefaultState();
    state.sheetMode = "half";
    const host = {
      state,
      mission: () => buildMission(state),
      validation: () => validateLocal(buildMission(state), state),
      exportReady: () => true,
      hasGeometry: () => false,
      hasGrid: () => false,
      setSetting: vi.fn(),
      resolveAction: vi.fn(),
      importPlaceholder: vi.fn(),
      exportKmz: vi.fn(),
      exportCapabilityProbe: vi.fn(),
      browseInstallRoot: vi.fn(),
      scanDjiFlyInstall: vi.fn(),
      dryRunDjiFlyInstall: vi.fn(),
      applyDjiFlyInstall: vi.fn(),
      setInstallRoot: vi.fn(),
      setInstallPlaceholder: vi.fn(),
      simulate: vi.fn(),
      applyAltitude: vi.fn(),
      saveState: vi.fn()
    };
    const sheet = new Sheet(host);
    sheet.render();
    const text = document.getElementById("sheetBody")!.textContent ?? "";
    expect(text).toContain("Obstacle avoidance");
    expect(text).toContain("Bypass obstacles if DJI Fly supports it");
    expect(text).toContain("Export KMZ with advisory report");
    expect(text).toContain("How to load this mission in DJI Fly");
    expect(text).toContain("Install generated mission into DJI Fly");
    expect(text).toContain("Phone is connected to Windows while DroneStrata runs in WSL");
    expect(text).toContain("Browse server path");
    expect(text).toContain("Operator's phone");
    expect(text).toContain("Portable Device/MTP");
    expect(text).toContain("/mnt/c");
  });

  it("offers discard and manifest download only while an optimized plan is applied", () => {
    document.body.innerHTML = `
      <section id="sheet" data-mode="half">
        <div id="sheetHandle"></div>
        <span id="readinessPill"></span>
        <span id="readinessText"></span>
        <span id="missionTitle"></span>
        <div id="sheetBody"></div>
      </section>
    `;
    const state = createDefaultState();
    state.sheetMode = "half";
    state.polygon = [
      { lat: 0, lon: 0 },
      { lat: 0, lon: 0.001 },
      { lat: 0.001, lon: 0.001 }
    ];
    const discardAcquisitionPlan = vi.fn();
    const downloadAcquisitionManifest = vi.fn();
    const host = {
      state,
      mission: () => buildMission(state),
      validation: () => validateLocal(buildMission(state), state),
      exportReady: () => true,
      hasGeometry: () => true,
      hasGrid: () => false,
      setSetting: vi.fn(),
      resolveAction: vi.fn(),
      importPlaceholder: vi.fn(),
      exportKmz: vi.fn(),
      exportCapabilityProbe: vi.fn(),
      browseInstallRoot: vi.fn(),
      scanDjiFlyInstall: vi.fn(),
      dryRunDjiFlyInstall: vi.fn(),
      applyDjiFlyInstall: vi.fn(),
      setInstallRoot: vi.fn(),
      setInstallPlaceholder: vi.fn(),
      simulate: vi.fn(),
      optimizeAcquisition: vi.fn(),
      acquisitionSummary: (): Record<string, any> | null => null,
      downloadAcquisitionManifest,
      discardAcquisitionPlan,
      applyAltitude: vi.fn(),
      saveState: vi.fn()
    };
    const sheet = new Sheet(host);
    sheet.render();
    expect(document.getElementById("discardAcquisitionPlanBtn")).toBeNull();
    expect(document.getElementById("downloadAcquisitionManifestBtn")).toBeNull();

    host.acquisitionSummary = () => ({
      level_count: 2,
      photograph_count: 14,
      target_product_tier: "survey",
      oblique_tie_count: 0,
      flight_distance_m: 511
    });
    sheet.render();
    const text = document.getElementById("sheetBody")!.textContent ?? "";
    expect(text).toContain("2 levels · 14 photos");
    expect(text).toContain("Re-optimize");
    (document.getElementById("discardAcquisitionPlanBtn") as HTMLButtonElement).click();
    (document.getElementById("downloadAcquisitionManifestBtn") as HTMLButtonElement).click();
    expect(discardAcquisitionPlan).toHaveBeenCalledTimes(1);
    expect(downloadAcquisitionManifest).toHaveBeenCalledTimes(1);
  });

  it("enables apply only for an unexpired server plan and states MTP limits", () => {
    document.body.innerHTML = `
      <section id="sheet" data-mode="half">
        <div id="sheetHandle"></div>
        <span id="readinessPill"></span>
        <span id="readinessText"></span>
        <span id="missionTitle"></span>
        <div id="sheetBody"></div>
      </section>
    `;
    const state = createDefaultState();
    state.sheetMode = "half";
    state.installTool.waypointRoot = "This PC\\Phone\\waypoint";
    state.installTool.selectedPlaceholder = "placeholder";
    state.installTool.dryRunReport = {
      ok: true,
      plan_id: "dji-plan-current",
      expires_at: new Date(Date.now() + 60_000).toISOString(),
      rollback_supported: false,
      states: { placeholder_selected: true }
    };
    const host = {
      state,
      mission: () => buildMission(state),
      validation: () => validateLocal(buildMission(state), state),
      exportReady: () => true,
      hasGeometry: () => false,
      hasGrid: () => false,
      setSetting: vi.fn(), resolveAction: vi.fn(), importPlaceholder: vi.fn(), exportKmz: vi.fn(),
      exportCapabilityProbe: vi.fn(), browseInstallRoot: vi.fn(), scanDjiFlyInstall: vi.fn(),
      dryRunDjiFlyInstall: vi.fn(), applyDjiFlyInstall: vi.fn(), setInstallRoot: vi.fn(),
      setInstallPlaceholder: vi.fn(), simulate: vi.fn(), applyAltitude: vi.fn(), saveState: vi.fn()
    };
    const sheet = new Sheet(host);

    sheet.render();

    expect((document.getElementById("applyInstallBtn") as HTMLButtonElement).disabled).toBe(false);
    expect(document.getElementById("sheetBody")!.textContent).toContain("cannot create a restorable backup");

    state.installTool.dryRunReport.expires_at = new Date(Date.now() - 1_000).toISOString();
    sheet.render();
    expect((document.getElementById("applyInstallBtn") as HTMLButtonElement).disabled).toBe(true);
    expect(document.getElementById("sheetBody")!.textContent).toContain("Preview expired");
  });

  it("allows automatic import preparation to refresh missing controller evidence", () => {
    document.body.innerHTML = `
      <section id="sheet" data-mode="half">
        <div id="sheetHandle"></div>
        <span id="readinessPill"></span>
        <span id="readinessText"></span>
        <span id="missionTitle"></span>
        <div id="sheetBody"></div>
      </section>
    `;
    const state = createDefaultState();
    state.sheetMode = "half";
    state.missionType = "manual";
    state.manualPoints = [
      { lat: -3.1, lon: -60.0, alt_m: 40 },
      { lat: -3.1, lon: -59.999, alt_m: 40 }
    ];
    const host = {
      state,
      mission: () => buildMission(state),
      validation: () => validateLocal(buildMission(state), state),
      exportReady: () => false,
      hasGeometry: () => true,
      hasGrid: () => false,
      setSetting: vi.fn(), resolveAction: vi.fn(), importPlaceholder: vi.fn(), exportKmz: vi.fn(),
      exportCapabilityProbe: vi.fn(), browseInstallRoot: vi.fn(), scanDjiFlyInstall: vi.fn(),
      dryRunDjiFlyInstall: vi.fn(), applyDjiFlyInstall: vi.fn(), setInstallRoot: vi.fn(),
      setInstallPlaceholder: vi.fn(), simulate: vi.fn(), applyAltitude: vi.fn(), saveState: vi.fn()
    };

    new Sheet(host).render();

    const prepare = document.getElementById("dryRunInstallBtn") as HTMLButtonElement;
    expect(prepare.disabled).toBe(false);
    expect(prepare.textContent).toContain("Prepare automatic import");
  });
});
